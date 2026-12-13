"""
Spot launch mode as Backend.AI accelerator plugins (SPEC 2.12).

`gpu_spot_1..5` each offer `<key>.shares` for one GPU model, e.g. `cuda-pro6000-spot.shares`. A
spot session is a normal Backend.AI session that requests an amount of GPUs (one GPU = 1, any
multiple of 0.01, it may exceed 1) from the WebUI session launcher; several spot sessions can share
a GPU up to a total of 1. The request is cut into pieces of `unit` (config, default 1.0) plus one
smaller remainder, and each piece gets a GPU of its own (SPEC 2.12). The slot capacity is the
number of GPUs of that model the idleness monitor currently judges lendable or lent, re-read every
time the agent refreshes its slots (30 s in 26.8), so the manager only schedules spot sessions
while there is room. This plugin picks the GPU of each piece (LENDABLE ones) and caps its memory
with HAMi-core; the session sees only the GPUs that got pieces. The other GPUs of the model are
attached too, because cuda-checkpoint can only move a process to a GPU it can see, but capped at
1 MiB so the session cannot use them. Moving a piece when the owner comes back is the monitor's job.

The monitor runs in a background thread of the agent itself, started by the first spot plugin
that initialises (SPEC 2.13); there is no separate service.

The owner-side plugin (`gpu_slot_N` or `cuda_frac`) keeps the GPUs themselves; this plugin claims
none of them and only exposes one pool device per model.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import aiodocker
from aiodocker.exceptions import DockerError

from ai.backend.agent.resources import (
    AbstractAllocMap,
    AbstractComputePlugin,
    DeviceSlotInfo,
    FractionAllocMap,
)
from ai.backend.agent.stats import (
    ContainerMeasurement,
    Measurement,
    MetricTypes,
    NodeMeasurement,
    ProcessMeasurement,
    StatContext,
)
from ai.backend.agent.types import MountInfo
from ai.backend.common.types import (
    AcceleratorMetadata,
    DeviceId,
    DeviceModelInfo,
    DeviceName,
    MetricKey,
    MountTypes,
    SlotName,
    SlotTypes,
)

from .. import __version__, devalloc, spotstatus
from ..browser import browser_environ
from ..browser.mounts import browser_mount_infos
from ..nvml import FakeNvmlReader, GpuInfo, NvmlError, NvmlReader, open_reader
from ..fraction import HAMI_LOG_LEVEL, MEMORY_SHARED_CACHE
from ..paths import agent_state_dir, default_cuda_checkpoint, default_hook_path
from ..spot.ckpt import CONTAINER_CUDA_CHECKPOINT, CONTAINER_STATE_FILE, OOM_SIGNAL, RESUME_SIGNAL
from ..selection import GpuSelector, key_label, validate_key
from ..spot.config import Config as SpotConfigFile
from ..spot.hostinfo import node_size
from ..spot.pool import Pool, resolve as resolve_pool
from .plugin import (
    DEVICE_CAPABILITIES,
    AllocationStrategy,
    PROCESSING_UNITS,
    CUDAFracDevice,
    PluginNotConfigured,
    _device_name_kwarg,
    get_resource_spec_from_container,
)

log = logging.getLogger("ai.backend.labgpu.accelerator.spot")

POOL_DEVICE_ID = DeviceId("spot")

# Env handed to spot containers; the monitor recognises spot sessions by it (SPEC 2.12).
ENV_SPOT = "LABGPU_SPOT"
ENV_SPOT_UUIDS = "LABGPU_SPOT_UUIDS"
CONTAINER_PYTHON_DIR = "/opt/labgpu/python"
CONTAINER_PROFILE = "/etc/profile.d/labgpu-spot.sh"
INJECT_DIR = Path(__file__).resolve().parent.parent / "spot" / "inject"
RESERVE_SECONDS = 120.0  # how long a share handed to a new session stays taken before the monitor reports it
QUANTUM = Decimal("0.01")  # smallest spot share (SPEC 2.12)


class LabGpuSpotPlugin(AbstractComputePlugin):
    config_watch_enabled = False

    entry_name: str = ""
    key = DeviceName("spot")
    slot_types: Sequence[tuple[SlotName, SlotTypes]] = ()
    exclusive_slot_types: set[str] = set()
    display_name: str | None = None
    display_unit: str | None = None
    selector: GpuSelector = GpuSelector()
    enabled: bool = True
    spot_status_path: Path = Path("./var/lib/backend.ai/labgpu") / spotstatus.STATUS_FILE
    spot_status_max_age: float = spotstatus.DEFAULT_MAX_AGE

    _nvml: NvmlReader | FakeNvmlReader | None = None
    _gpus: list[GpuInfo] | None = None
    _monitor: Any = None  # the BackgroundMonitor this instance started, if any
    hook_path: Path = default_hook_path()
    cuda_checkpoint: Path = Path("cuda-checkpoint")
    _handed_out: list[tuple[str, float, float]] | None = None  # (GPU uuid, when, share) handed to new sessions
    _container_uuids: dict[str, list[str]] | None = None  # container -> its LABGPU_SPOT_UUIDS
    pool: Pool | None = None  # shared spot pool (SPEC 2.16); None keeps the SPEC 2.12 behaviour
    unit: Decimal = Decimal(1)  # default allocation unit: a request is cut into pieces of this size (SPEC 2.12)

    @property
    def slot(self) -> SlotName:
        return SlotName(f"{self.key}.shares")

    @property
    def is_fake(self) -> bool:
        return bool(getattr(self._nvml, "is_fake", False))

    async def init(self, context: Any | None = None) -> None:
        cfg = self.plugin_config
        raw_key = cfg.get("key")
        if not raw_key:
            raise PluginNotConfigured(
                f"{self.entry_name}: set config/plugins/accelerator/{self.entry_name}/key to use it"
            )
        self.key = DeviceName(validate_key(str(raw_key)))
        self.selector = GpuSelector.from_config(dict(cfg))
        self.display_name = cfg.get("display_name")
        self.display_unit = cfg.get("display_unit")
        state_dir = agent_state_dir(self.local_config)
        self.spot_status_path = (
            Path(cfg["spot_status_path"]) if cfg.get("spot_status_path") else state_dir / spotstatus.STATUS_FILE
        )
        self.spot_status_max_age = float(cfg.get("spot_status_max_age", spotstatus.DEFAULT_MAX_AGE))
        self.hook_path = Path(cfg["hook_path"]) if cfg.get("hook_path") else default_hook_path()
        self.unit = self._read_unit(cfg.get("unit"))
        self._handed_out = []
        self.slot_types = ((self.slot, SlotTypes.COUNT),)
        self.exclusive_slot_types = {str(self.slot)}
        try:
            self._nvml = open_reader()
            await self._list_gpus()
        except NvmlError as e:
            log.error("[%s] NVML unavailable (%s); disabled.", self.entry_name, e)
            self.enabled = False
            return
        if not self.hook_path.is_file():
            # SPEC 2.12: a spot session without a memory cap could starve the owner; offer none.
            log.error(
                "[%s] HAMi-core %s not found: spot memory cannot be capped, spot slots disabled.",
                self.entry_name,
                self.hook_path,
            )
            self.enabled = False
            return
        # SPEC 2.13: every gpu_spot_N loads on every node, but only one with GPUs of its model here
        # may start the monitor or size the pool, so a node never runs on another node's settings.
        if self._gpus:
            if str(cfg.get("monitor_enabled", "true")).lower() not in ("0", "false", "no"):
                self._start_monitor(cfg.get("monitor") or {}, state_dir)
            self.pool = self._read_pool(cfg.get("monitor") or {})
        spot_section = (cfg.get("monitor") or {}).get("spot") or {}
        self.cuda_checkpoint = (
            Path(spot_section["cuda_checkpoint"])
            if spot_section.get("cuda_checkpoint")
            else default_cuda_checkpoint()
        )
        log.info(
            "[%s] labgpu %s spot: key=%s gpus=%s",
            self.entry_name,
            __version__,
            self.key,
            [g.uuid for g in self._gpus or []],
        )

    def _read_unit(self, raw: Any) -> Decimal:
        """`unit` (SPEC 2.12): 0 < unit <= 1 in steps of 0.01; anything else is logged and means 1.0."""
        if raw is None or str(raw).strip() == "":
            return Decimal(1)
        try:
            unit = Decimal(str(raw).strip())
            if 0 < unit <= 1 and unit == unit.quantize(QUANTUM):
                return unit
        except (InvalidOperation, ValueError):
            pass
        log.error("[%s] bad spot unit %r (need 0 < unit <= 1 in steps of 0.01); using 1.0", self.entry_name, raw)
        return Decimal(1)

    def _read_pool(self, sections: Mapping[str, Any]) -> Pool | None:
        """`monitor/pool/*` (SPEC 2.16.1). Set it the same on every gpu_spot_N of a node. Bad values: no pool."""
        try:
            pool_cfg = SpotConfigFile.from_dict({k: dict(v) for k, v in sections.items()}).pool
        except (ValueError, TypeError) as e:
            log.error("[%s] bad spot monitor settings (%s); the shared pool stays off", self.entry_name, e)
            return None
        pool, notes = resolve_pool(pool_cfg, *node_size()) if pool_cfg.enabled else (None, [])
        for level, text in notes:
            getattr(log, level)("[%s] spot pool: %s", self.entry_name, text)
        if pool is not None:
            log.warning(
                "[%s] spot pool on: %d slots, GPU goes to the first spot session that uses it (SPEC 2.16)",
                self.entry_name, pool.slots,
            )
        return pool

    def _start_monitor(self, sections: Mapping[str, Any], state_dir: Path) -> None:
        """
        Run the spot monitor in this agent unless another spot plugin already does (SPEC 2.13).
        Its settings are this plugin's etcd `monitor/<section>/<key>`; state goes to `state_dir`.
        """
        from ..spot.daemon import BackgroundMonitor, Controller
        from ..spot.docker import DockerCli

        def make() -> Controller:
            cfg = SpotConfigFile.from_dict({k: dict(v) for k, v in sections.items()})
            if "state_dir" not in sections.get("controller", {}):
                cfg = replace(cfg, controller=replace(cfg.controller, state_dir=state_dir))
            return Controller(cfg, open_reader(), DockerCli())

        try:
            self._monitor = BackgroundMonitor.ensure_started(make)
        except Exception:
            log.exception("[%s] could not start the spot monitor; spot slots stay at 0", self.entry_name)

    async def _list_gpus(self) -> list[GpuInfo]:
        if self._gpus is None:
            if self._nvml is None:
                return []
            gpus = await asyncio.to_thread(self._nvml.list_gpus)
            self._gpus = [g for g in gpus if self.selector.matches(g.name, g.total_memory, g.uuid)]
        return self._gpus

    async def cleanup(self) -> None:
        if self._monitor is not None:
            await asyncio.to_thread(self._monitor.stop)
            self._monitor = None
        if self._nvml is not None:
            self._nvml.close()

    async def update_plugin_config(self, new_plugin_config: Mapping[str, Any]) -> None:
        pass

    # ---- devices & slots ----

    async def list_devices(self) -> Collection[CUDAFracDevice]:
        gpus = await self._list_gpus() if self.enabled else []
        if not gpus:
            return []
        first = gpus[0]
        return [
            CUDAFracDevice(
                model_name=first.name,
                uuid="",
                device_id=POOL_DEVICE_ID,
                hw_location="labgpu-spot-pool",
                numa_node=None,
                memory_size=max(g.total_memory for g in gpus),
                processing_units=PROCESSING_UNITS,
                **_device_name_kwarg(self.key),
            )
        ]

    async def available_slots(self) -> Mapping[SlotName, Decimal]:
        gpus = await self._list_gpus() if self.enabled else []
        status = await asyncio.to_thread(
            spotstatus.read_status, self.spot_status_path, time.time(), self.spot_status_max_age
        )
        uuids = [g.uuid for g in gpus]
        if self.pool is not None:
            # SPEC 2.16.5: sessions may outnumber GPUs; the GPU is first come, first served.
            return {self.slot: Decimal(spotstatus.pool_slots(uuids, status, self.pool.slots))}
        return {self.slot: Decimal(spotstatus.spot_capacity(uuids, status))}

    async def create_alloc_map(self) -> AbstractAllocMap:
        # The agent builds allocation maps once at start, so the pool is sized for every GPU of
        # the model; the manager is held back by the live capacity in available_slots().
        gpus = await self._list_gpus() if self.enabled else []
        size = self.pool.slots if self.pool is not None else len(gpus)
        devices = (
            {POOL_DEVICE_ID: DeviceSlotInfo(SlotTypes.COUNT, self.slot, Decimal(size))}
            if gpus
            else {}
        )
        # Fractional: a spot session asks for a share of one GPU (SPEC 2.12).
        return FractionAllocMap(
            device_slots=devices,
            exclusive_slot_types=self.exclusive_slot_types,
            allocation_strategy=AllocationStrategy.FILL,
            quantum_size=QUANTUM,
        )

    def _allocated(self, device_alloc: Any) -> Decimal:
        amounts = devalloc.amounts_for_slot(device_alloc, str(self.slot))
        return sum(amounts.values(), Decimal(0))

    # ---- container creation ----

    def _pick(self, pieces: Sequence[Decimal]) -> list[spotstatus.PiecePlacement]:
        """
        The GPU of every piece of a new spot session and its memory cap (SPEC 2.12): largest piece
        first, each to the GPU it leaves fullest, pieces on one GPU merged. Largest share first.
        """
        uuids = [g.uuid for g in self._gpus or []]
        now = time.time()
        if self.pool is not None:
            placed = self._pick_idle(pieces, uuids)
        else:
            handed = [h for h in (self._handed_out or []) if now - h[1] < RESERVE_SECONDS]
            status = spotstatus.read_status(self.spot_status_path, now, self.spot_status_max_age)
            taken = spotstatus.unreported(handed, status)
            placed = spotstatus.pick_spot_pieces(uuids, status, pieces, taken)
            for p in placed:
                if p.uuid and p.share < p.requested:
                    # Fragmented: the manager saw enough share in total, but no single GPU has it.
                    log.warning(
                        "[%s] no GPU has room for a piece of %s; placed on %s with %s of it until the monitor moves it",
                        self.entry_name, p.requested, p.uuid, p.share,
                    )
                elif not p.uuid:
                    # The manager only schedules while there is room, so this is a race; the monitor
                    # will move or park the session. Cap it hard meanwhile.
                    log.warning("[%s] no lendable GPU for a piece of a new spot session", self.entry_name)
            placed = [
                p if p.uuid else spotstatus.PiecePlacement(uuids[0] if uuids else "", p.requested, p.requested, 0)
                for p in placed
            ]
        merged = spotstatus.merge_placements(placed)
        if self.pool is None:
            self._handed_out = [*handed, *((p.uuid, now, float(p.share)) for p in merged if p.uuid)]
        return merged

    def _pick_idle(self, pieces: Sequence[Decimal], uuids: Sequence[str]) -> list[spotstatus.PiecePlacement]:
        """
        Pool mode (SPEC 2.16.4): no share is reserved. Each piece starts on the GPU with the most
        room (counting the pieces just placed) as a starting point only; the monitor opens its
        device file only while that GPU can host spots and moves an idle session to a roomier GPU
        when it fills up.
        """
        status = spotstatus.read_status(self.spot_status_path, time.time(), self.spot_status_max_age)
        placed: list[spotstatus.PiecePlacement] = []
        given: dict[str, float] = {}
        for p in sorted(pieces, reverse=True):
            picked = spotstatus.pick_idle_gpu(uuids, status, float(p), given)
            if picked is None:
                # Every GPU is the owners' (or the status is unknown): created anyway, with a hard cap;
                # the monitor keeps its devices closed until a GPU can host it.
                placed.append(spotstatus.PiecePlacement(uuids[0] if uuids else "", p, p, 0))
                continue
            uuid, capacity, usable = picked
            given[uuid] = given.get(uuid, 0.0) + float(p)
            placed.append(spotstatus.PiecePlacement(uuid, p, p, int(capacity * usable)))
        return placed

    async def generate_docker_args(self, docker: Any, device_alloc: Any) -> Mapping[str, Any]:
        if not self.enabled or self._allocated(device_alloc) <= 0:
            return {}
        gpus = self._gpus or []
        total = self._allocated(device_alloc)
        pieces = spotstatus.split_pieces(total, self.unit)
        placed = await asyncio.to_thread(self._pick, pieces)
        # Programs see only the GPUs that got pieces (cuda:0, cuda:1, ... largest share first), so
        # they cannot touch the others at all; the others stay attached because cuda-checkpoint
        # moves a process only to an attached GPU, visible to it or not (SPEC 2.12, checked on the
        # lab servers).
        env = {
            ENV_SPOT: "1",
            ENV_SPOT_UUIDS: ",".join(g.uuid for g in gpus),
            **spotstatus.piece_env(placed, [g.uuid for g in gpus], self.unit, total),
            "CUDA_DEVICE_MEMORY_SHARED_CACHE": MEMORY_SHARED_CACHE,
            "LIBCUDA_LOG_LEVEL": HAMI_LOG_LEVEL,
            # SPEC 2.12: the out-of-memory error for a session that cannot be moved.
            "PYTHONPATH": CONTAINER_PYTHON_DIR,
            "BASH_ENV": CONTAINER_PROFILE,
            "LABGPU_SPOT_OOM_SIGNAL": str(OOM_SIGNAL),
            # SPEC 2.15: state file and resume signal for programs that wait for a GPU again.
            "LABGPU_SPOT_STATE_FILE": CONTAINER_STATE_FILE,
            "LABGPU_SPOT_RESUME_SIGNAL": str(RESUME_SIGNAL),
            **browser_environ(self.key),
        }
        args: dict[str, Any] = {"Env": [f"{k}={v}" for k, v in env.items()]}
        if not self.is_fake:
            # NVML indices, not UUIDs: the stock cuda plugin looks DeviceIDs up by index when it
            # gathers container stats and fails on anything else.
            indices = [str(g.index) for g in gpus]
            args["HostConfig"] = {
                "DeviceRequests": [
                    {"Driver": "nvidia", "DeviceIDs": indices, "Capabilities": DEVICE_CAPABILITIES}
                ],
            }
        return args

    async def get_hooks(self, distro: str, arch: str) -> Sequence[Path]:
        return [self.hook_path] if self.enabled else []

    async def generate_resource_data(self, device_alloc: Any) -> Mapping[str, str]:
        return {}

    async def get_attached_devices(self, device_alloc: Any) -> Sequence[DeviceModelInfo]:
        if not self.enabled or self._allocated(device_alloc) <= 0:
            return []
        gpus = self._gpus or []
        return [
            {
                "device_id": POOL_DEVICE_ID,
                "model_name": gpus[0].name if gpus else "",
                "data": {"smp": PROCESSING_UNITS, "mem": max((g.total_memory for g in gpus), default=0)},
            }
        ]

    async def restore_from_container(self, container: Any, alloc_map: AbstractAllocMap) -> None:
        if not self.enabled:
            return
        resource_spec = await get_resource_spec_from_container(container.backend_obj)
        if resource_spec is None:
            return
        allocated = devalloc.amounts_for_slot(
            resource_spec.allocations.get(self.key, {}), str(self.slot)
        )
        alloc_map.apply_allocation({self.slot: {DeviceId(d): a for d, a in allocated.items()}})

    async def get_docker_networks(self, device_alloc: Any) -> list[str]:
        return []

    async def generate_mounts(self, source_path: Path, device_alloc: Any) -> list[MountInfo]:
        """cuda-checkpoint, read-only, for the monitor to run inside the container (SPEC 2.13)."""
        if not self.enabled or self._allocated(device_alloc) <= 0:
            return []
        tool = self.cuda_checkpoint
        if not tool.is_file():
            log.warning("[%s] %s not found: this spot session cannot be moved", self.entry_name, tool)
            return self._inject_mounts(source_path)
        return [MountInfo(MountTypes.BIND, tool, Path(CONTAINER_CUDA_CHECKPOINT)), *self._inject_mounts(source_path)]

    def _inject_mounts(self, source_path: Path) -> list[MountInfo]:
        return [
            # SPEC 1.14: xdg-open that hands URLs to the WebUI desktop app.
            *browser_mount_infos(self.key, source_path),
            # sitecustomize.py: torch.OutOfMemoryError on the monitor's signal, GPU order after moves.
            MountInfo(MountTypes.BIND, INJECT_DIR, Path(CONTAINER_PYTHON_DIR)),
            # The same GPU order for shells (and so nvidia-smi) started after a move.
            MountInfo(MountTypes.BIND, INJECT_DIR / "labgpu-spot.sh", Path(CONTAINER_PROFILE)),
        ]

    # ---- metadata ----

    def get_version(self) -> str:
        return __version__

    async def extra_info(self) -> Mapping[str, Any]:
        return {"labgpu_spot": "true" if self.enabled else "false"}

    def get_metadata(self) -> AcceleratorMetadata:
        # Nothing here may depend on this node's GPUs: the manager keeps one metadata per slot,
        # reported by whichever agent, so every node must say the same (SPEC 2.12).
        base = key_label(str(self.key))
        return {
            "slot_name": str(self.slot),
            "human_readable_name": self.display_name or f"{base} Spot",
            "description": "Spot GPU share (lent while the owner is idle)",
            "display_unit": self.display_unit or f"{base}-SPOT",
            "number_format": {"binary": False, "round_length": 2},
            "display_icon": "gpu1",
        }

    # ---- statistics: GPU usage of spot sessions is reported by the owner-side plugin (SPEC 1.9);
    # this plugin only reports what each spot session is going through (SPEC 2.14) ----

    async def gather_node_measures(self, ctx: StatContext) -> Sequence[NodeMeasurement]:
        return []

    async def gather_container_measures(
        self, ctx: StatContext, container_ids: Sequence[str]
    ) -> Sequence[ContainerMeasurement]:
        if not self.enabled or not container_ids:
            return []
        states = await asyncio.to_thread(
            spotstatus.read_spot_sessions, self.spot_status_path, time.time(), self.spot_status_max_age
        )
        if not states:
            return []
        own = {g.uuid for g in self._gpus or []}
        figures = spotstatus.spot_session_states(await self._spot_uuids_of(container_ids), own, states)
        if not figures:
            return []
        # capacity 1 lets readers undo the manager summing duplicate series after agent restarts
        return [
            ContainerMeasurement(
                MetricKey(f"{self.key}_spot_state"),
                MetricTypes.GAUGE,
                unit_hint="count",
                stats_filter=frozenset(),
                per_container={
                    cid: Measurement(Decimal(spotstatus.SPOT_SESSION_CODES[f.state]), Decimal(1))
                    for cid, f in figures.items()
                },
            ),
            ContainerMeasurement(
                MetricKey(f"{self.key}_spot_since"),
                MetricTypes.GAUGE,
                unit_hint="count",
                stats_filter=frozenset(),
                per_container={cid: Measurement(Decimal(int(f.since)), Decimal(1)) for cid, f in figures.items()},
            ),
        ]

    async def _spot_uuids_of(self, container_ids: Sequence[str]) -> dict[str, list[str]]:
        """Container id -> GPUs it may be moved between (LABGPU_SPOT_UUIDS); each container is inspected once."""
        cache = self._container_uuids if self._container_uuids is not None else {}
        missing = [cid for cid in container_ids if cid not in cache]
        if missing:
            try:
                async with aiodocker.Docker() as docker:
                    for cid in missing:
                        try:
                            container = await docker.containers.get(cid)
                            env = ((await container.show()).get("Config") or {}).get("Env") or []
                        except DockerError:
                            env = []
                        cache[cid] = spotstatus.uuids_from_env(env, ENV_SPOT_UUIDS)
            except DockerError as e:
                log.warning("[%s] cannot inspect containers for spot states: %r", self.entry_name, e)
        self._container_uuids = {cid: cache[cid] for cid in container_ids if cid in cache}
        return self._container_uuids

    async def gather_process_measures(
        self, ctx: StatContext, pid_map: Mapping[int, str]
    ) -> Sequence[ProcessMeasurement]:
        return []


class SpotSlotPlugin1(LabGpuSpotPlugin):
    entry_name = "gpu_spot_1"


class SpotSlotPlugin2(LabGpuSpotPlugin):
    entry_name = "gpu_spot_2"


class SpotSlotPlugin3(LabGpuSpotPlugin):
    entry_name = "gpu_spot_3"


class SpotSlotPlugin4(LabGpuSpotPlugin):
    entry_name = "gpu_spot_4"


class SpotSlotPlugin5(LabGpuSpotPlugin):
    entry_name = "gpu_spot_5"
