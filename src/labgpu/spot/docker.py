"""
Find the Backend.AI session containers on this node and the GPUs they hold (SPEC 2.3), telling
spot sessions (env `LABGPU_SPOT=1`, SPEC 2.12) apart from owners.

Parsing is pure; `DockerCli` only runs `docker ps` / `docker inspect`.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

KERNEL_LABEL = "ai.backend.kernel-id"
ENV_SPOT = "LABGPU_SPOT"
ENV_SPOT_UUIDS = "LABGPU_SPOT_UUIDS"
ENV_SPOT_PIECES = "LABGPU_SPOT_PIECES"
ENV_SPOT_CAPS = "LABGPU_SPOT_CAPS"


class DockerError(RuntimeError):
    pass


@dataclass(frozen=True)
class OwnerContainer:
    id: str
    pid: int
    gpu_refs: tuple[str, ...]  # UUIDs, NVML indices, or "all"


@dataclass(frozen=True)
class SpotContainer:
    id: str
    pid: int
    uuids: tuple[str, ...]  # every GPU attached to it: where it may run or be moved to
    gpu: str = ""  # the first GPU the spot plugin gave it (legacy LABGPU_SPOT_GPU at creation)
    share: float = 1.0  # the amount it holds in GPUs (LABGPU_SPOT_SHARE, SPEC 2.12); one GPU = 1
    cap: int = 0  # memory limit the plugin gave its first piece at creation, bytes (LABGPU_SPOT_CAP, MiB); 0 unknown
    pieces: tuple[tuple[str, float], ...] = ()  # (GPU UUID, share) per piece, CUDA index order (LABGPU_SPOT_PIECES)
    caps: tuple[int, ...] = ()  # memory limit of each piece at creation, bytes (LABGPU_SPOT_CAPS, MiB); () unknown
    user: str = ""  # "uid:gid" of the session user (LOCAL_USER_ID / LOCAL_GROUP_ID), "" unknown
    config_dir: str = ""  # host path mounted at /home/config, for the state file (SPEC 2.15)
    cpus: int = 0  # CPU cores it asked for (cpuset size), 0 unknown; for the pool figures (SPEC 2.16.5)
    mem: int = 0  # memory limit it asked for, bytes, 0 none or unknown

    def held_pieces(self) -> tuple[tuple[str, float], ...]:
        """(GPU, share) per piece it was given; an older session without pieces has its one GPU."""
        return self.pieces or (((self.gpu, min(self.share, 1.0)),) if self.gpu else ())

    def cap_of(self, gpu: str) -> int:
        """The memory limit (bytes) it was created with on `gpu`, 0 unknown."""
        for (u, _), cap in zip(self.pieces, self.caps):
            if u == gpu:
                return cap
        return self.cap if gpu == self.gpu else 0


def parse_pieces(value: str | None) -> tuple[tuple[str, float], ...]:
    """`<GPU UUID>:<share>,...` (LABGPU_SPOT_PIECES); malformed entries are skipped (SPEC 2.12)."""
    out: list[tuple[str, float]] = []
    for item in (value or "").split(","):
        uuid, _, text = item.strip().rpartition(":")
        try:
            share = float(text)
        except ValueError:
            continue
        if uuid and 0 < share <= 1:
            out.append((uuid, share))
    return tuple(out)


def parse_share(value: str | None) -> float:
    """A spot session's share of one GPU; missing or invalid means a whole GPU (SPEC 2.12)."""
    try:
        share = float(value) if value else 1.0
    except ValueError:
        return 1.0
    return share if 0 < share <= 1 else 1.0


def _env(inspect: Mapping[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in (inspect.get("Config") or {}).get("Env") or []:
        key, _, value = item.partition("=")
        env[key] = value
    return env


def parse_gpu_refs(inspect: Mapping[str, Any]) -> tuple[str, ...]:
    """GPU references attached to a container, in SPEC 2.3 precedence order."""
    env = _env(inspect)
    if env.get("LABGPU_DEVICE_UUIDS"):
        return tuple(x for x in env["LABGPU_DEVICE_UUIDS"].split(",") if x)
    refs: list[str] = []
    for req in (inspect.get("HostConfig") or {}).get("DeviceRequests") or []:
        if req.get("Driver") == "nvidia":
            if req.get("Count") == -1:
                return ("all",)
            refs.extend(req.get("DeviceIDs") or [])
    if refs:
        return tuple(refs)
    # NVIDIA_VISIBLE_DEVICES only attaches GPUs under the nvidia runtime. CUDA images set it to
    # "all" by default, so a CPU-only session (runc, no DeviceRequests) would otherwise count
    # as the owner of every GPU and block lending (seen on Secondary, 2026-09-28).
    if (inspect.get("HostConfig") or {}).get("Runtime") != "nvidia":
        return ()
    visible = env.get("NVIDIA_VISIBLE_DEVICES", "")
    if visible in ("", "void", "none"):
        return ()
    if visible == "all":
        return ("all",)
    return tuple(x.strip() for x in visible.split(",") if x.strip())


def parse_owner(inspect: Mapping[str, Any]) -> OwnerContainer:
    return OwnerContainer(
        id=inspect["Id"],
        pid=int((inspect.get("State") or {}).get("Pid") or 0),
        gpu_refs=parse_gpu_refs(inspect),
    )


def is_spot(inspect: Mapping[str, Any]) -> bool:
    return _env(inspect).get(ENV_SPOT) == "1"


def parse_spot(inspect: Mapping[str, Any]) -> SpotContainer:
    env = _env(inspect)
    pieces = parse_pieces(env.get(ENV_SPOT_PIECES))
    if pieces:
        gpu, share = pieces[0][0], sum(sh for _, sh in pieces)
    else:
        # A session created before pieces existed: one piece, `<LABGPU_SPOT_GPU>:<s>` (SPEC 2.12).
        gpu, share = env.get("LABGPU_SPOT_GPU", ""), parse_share(env.get("LABGPU_SPOT_SHARE"))
    caps = tuple(int(c) << 20 for c in env.get(ENV_SPOT_CAPS, "").split(",") if c.isdigit())
    return SpotContainer(
        id=inspect["Id"],
        pid=int((inspect.get("State") or {}).get("Pid") or 0),
        uuids=tuple(u for u in env.get(ENV_SPOT_UUIDS, "").split(",") if u),
        gpu=gpu,
        share=share,
        pieces=pieces,
        caps=caps if len(caps) == len(pieces) else (),
        cap=int(env["LABGPU_SPOT_CAP"]) << 20 if env.get("LABGPU_SPOT_CAP", "").isdigit() else 0,
        user=_session_user(env),
        config_dir=_config_dir(inspect),
        cpus=_cpuset_size((inspect.get("HostConfig") or {}).get("CpusetCpus")),
        mem=int((inspect.get("HostConfig") or {}).get("Memory") or 0),
    )


def _cpuset_size(cpuset: str | None) -> int:
    """Cores in a cpuset list such as "0-3,8"; 0 when empty or malformed."""
    total = 0
    try:
        for part in (cpuset or "").split(","):
            if not part.strip():
                continue
            lo, _, hi = part.partition("-")
            total += int(hi or lo) - int(lo) + 1
    except ValueError:
        return 0
    return total


def _config_dir(inspect: Mapping[str, Any]) -> str:
    for m in inspect.get("Mounts") or []:
        if m.get("Destination") == "/home/config":
            return str(m.get("Source") or "")
    return ""


def _session_user(env: Mapping[str, str]) -> str:
    uid, gid = env.get("LOCAL_USER_ID", ""), env.get("LOCAL_GROUP_ID", "")
    return f"{uid}:{gid or uid}" if uid.isdigit() and (not gid or gid.isdigit()) else ""


def split_sessions(
    inspects: Sequence[Mapping[str, Any]],
) -> tuple[list[OwnerContainer], list[SpotContainer]]:
    owners: list[OwnerContainer] = []
    spots: list[SpotContainer] = []
    for i in inspects:
        if is_spot(i):
            spots.append(parse_spot(i))
        else:
            owners.append(parse_owner(i))
    return owners, spots


class DockerCli:
    def __init__(self, docker: str = "docker", timeout: float = 30.0) -> None:
        self._docker = docker
        self._timeout = timeout

    def _run(self, *args: str) -> str:
        try:
            proc = subprocess.run(
                [self._docker, *args], capture_output=True, text=True, timeout=self._timeout
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise DockerError(f"docker {args[0]}: {e}") from e
        if proc.returncode != 0:
            raise DockerError(f"docker {args[0]} failed: {proc.stderr.strip()}")
        return proc.stdout

    def _inspect(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        return json.loads(self._run("inspect", *ids))

    def sessions(self) -> tuple[list[OwnerContainer], list[SpotContainer]]:
        ids = self._run("ps", "-q", "--no-trunc", "--filter", f"label={KERNEL_LABEL}").split()
        return split_sessions(self._inspect(ids))
