"""
Exercise CUDAFracPlugin against the real Backend.AI agent classes with a fake NVML.

Skipped unless `ai.backend.agent` is importable (Linux + Backend.AI installed or on PYTHONPATH).
"""

import asyncio
import json
from decimal import Decimal

import pytest

pytest.importorskip("ai.backend.agent.resources")

from ai.backend.common.types import SlotName  # noqa: E402

from labgpu.accelerator.plugin import (  # noqa: E402
    AllocationMode,
    CUDAFracPlugin,
    GpuSlotPlugin1,
    GpuSlotPlugin2,
    PluginNotConfigured,
)
from labgpu.selection import GpuClaimConflict  # noqa: E402
from labgpu.nvml import GpuInfo, GpuProcess, GpuSnapshot  # noqa: E402
from labgpu.sizes import GiB  # noqa: E402

GPUS = [
    GpuInfo(0, "GPU-aaaa", "NVIDIA A100", 40 * GiB, "00000000:01:00.0"),
    GpuInfo(1, "GPU-bbbb", "NVIDIA A100", 40 * GiB, "00000000:02:00.0"),
]
CID_A = "a" * 64
CID_B = "b" * 64


class FakeNvml:
    def list_gpus(self):
        return GPUS

    def snapshot(self, index):
        procs = {
            0: (GpuProcess(10, 8 * GiB, 30), GpuProcess(20, 4 * GiB, 10)),
            1: (GpuProcess(30, 2 * GiB, 5),),
        }[index]
        return GpuSnapshot(GPUS[index], sum(p.used_memory for p in procs), 40, procs)

    def driver_version(self):
        return "550.54"

    def close(self):
        pass


def make_plugin(**cfg) -> CUDAFracPlugin:
    p = CUDAFracPlugin({k: str(v) for k, v in cfg.items()}, {})
    p._read_config(p.plugin_config)
    p._nvml = FakeNvml()
    p.enabled = True
    p.fraction_enforced = p.mode == AllocationMode.FRACTIONAL
    p._set_slot_types()
    asyncio.run(p.list_devices())
    return p


def env_of(args):
    return dict(e.split("=", 1) for e in args["Env"])


def test_plugin_is_concrete_and_reports_slots():
    p = make_plugin()
    assert asyncio.run(p.available_slots()) == {SlotName("cuda.shares"): Decimal(2)}
    meta = p.get_metadata()
    assert meta["slot_name"] == "cuda.shares" and meta["display_unit"] == "fGPU"
    from labgpu.accelerator.plugin import short_model_name
    assert short_model_name("NVIDIA RTX PRO 5000 Blackwell") == "PRO5000"
    assert short_model_name("NVIDIA GeForce RTX 4050 Laptop GPU") == "RTX4050"
    assert short_model_name("NVIDIA RTX A6000") == "A6000"


def test_fractional_allocation_end_to_end():
    p = make_plugin()
    alloc_map = asyncio.run(p.create_alloc_map())
    alloc = alloc_map.allocate({SlotName("cuda.shares"): Decimal("0.5")})
    args = asyncio.run(p.generate_docker_args(None, alloc))
    req = args["HostConfig"]["DeviceRequests"][0]
    assert req["Driver"] == "nvidia" and len(req["DeviceIDs"]) == 1
    assert req["DeviceIDs"][0].startswith("GPU-")
    env = env_of(args)
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "20480m"
    assert env["CUDA_DEVICE_SM_LIMIT"] == "50"
    assert env["LABGPU_DEVICE_UUIDS"] == req["DeviceIDs"][0]
    data = asyncio.run(p.generate_resource_data(alloc))
    assert data["CUDA_RESOURCE_VIRTUALIZED"] == "1"
    attached = asyncio.run(p.get_attached_devices(alloc))
    assert attached[0]["data"]["mem"] == 20 * GiB
    assert asyncio.run(p.get_hooks("ubuntu22.04", "x86_64")) == [p.hook_path]


def test_fill_keeps_a_request_on_one_gpu_but_does_not_pack_sessions():
    p = make_plugin(allocation_strategy="fill")
    alloc_map = asyncio.run(p.create_alloc_map())
    whole = alloc_map.allocate({SlotName("cuda.shares"): Decimal("1")})
    assert len(whole[SlotName("cuda.shares")]) == 1
    # Upstream FILL starts from the most free GPU, so the next session goes elsewhere
    # (SPEC 4, open question on bin packing).
    other = alloc_map.allocate({SlotName("cuda.shares"): Decimal("0.25")})
    assert set(other[SlotName("cuda.shares")]).isdisjoint(whole[SlotName("cuda.shares")])


def test_one_and_a_half_gpus():
    p = make_plugin()
    alloc_map = asyncio.run(p.create_alloc_map())
    alloc = alloc_map.allocate({SlotName("cuda.shares"): Decimal("1.5")})
    env = env_of(asyncio.run(p.generate_docker_args(None, alloc)))
    assert len(env["LABGPU_DEVICE_UUIDS"].split(",")) == 2
    limited = [k for k in env if k.startswith("CUDA_DEVICE_MEMORY_LIMIT_")]
    assert len(limited) == 1


def test_browser_opener_is_mounted_per_key(tmp_path):
    """SPEC 1.14: a GPU session gets xdg-open and $BROWSER; a session without GPUs does not."""
    p = make_plugin()
    alloc = asyncio.run(p.create_alloc_map()).allocate({SlotName("cuda.shares"): Decimal("0.5")})
    env = env_of(asyncio.run(p.generate_docker_args(None, alloc)))
    assert env["BROWSER"] == "/opt/labgpu/browser-cuda/xdg-open"
    (tmp_path / "work").mkdir()  # the kernel scratch: <scratch>/config/<key>, <scratch>/work
    conf = tmp_path / "config" / "cuda"
    mounts = {str(m.dst_path): m for m in asyncio.run(p.generate_mounts(conf, alloc))}
    assert set(mounts) == {"/opt/labgpu/browser-cuda", "/etc/profile.d/labgpu-browser-cuda.sh"}
    request = tmp_path / "work" / ".labgpu-browser" / "cuda"  # /home/work/.labgpu-browser/cuda
    assert request.is_file() and request.stat().st_mode & 0o777 == 0o666
    shim = mounts["/opt/labgpu/browser-cuda"].src_path / "xdg-open"
    assert shim.is_file() and shim.stat().st_mode & 0o111
    assert asyncio.run(p.generate_mounts(tmp_path, {})) == []


def test_discrete_mode_has_no_limits():
    p = make_plugin(allocation_mode="discrete")
    alloc_map = asyncio.run(p.create_alloc_map())
    alloc = alloc_map.allocate({SlotName("cuda.device"): Decimal(1)})
    env = env_of(asyncio.run(p.generate_docker_args(None, alloc)))
    assert not any(k.startswith("CUDA_DEVICE_") for k in env)
    assert p.get_metadata()["slot_name"] == "cuda.device"


def test_container_measures_are_per_process(monkeypatch):
    p = make_plugin()
    monkeypatch.setattr(
        FakeNvml, "container_of_pids", lambda self, pids: {10: CID_A, 20: CID_B, 30: CID_A},
        raising=False,
    )
    measures = asyncio.run(p.gather_container_measures(None, [CID_A, CID_B]))
    mem = {m.key: m for m in measures}["cuda_mem"].per_container
    util = {m.key: m for m in measures}["cuda_util"].per_container
    assert mem[CID_A].value == 10 * GiB and mem[CID_B].value == 4 * GiB
    assert util[CID_A].value == 35 and util[CID_A].capacity == 200
    assert util[CID_B].value == 10 and util[CID_B].capacity == 100


PRIMARY = {
    "driver": "fake",
    "gpus": [
        {"uuid": "GPU-p5000-72", "name": "NVIDIA RTX PRO 5000 Blackwell", "memory": "72g"},
        {"uuid": "GPU-p6000-1", "name": "NVIDIA RTX PRO 6000 Blackwell", "memory": "96g"},
        {"uuid": "GPU-p6000-2", "name": "NVIDIA RTX PRO 6000 Blackwell", "memory": "96g"},
        {"uuid": "GPU-a6000", "name": "NVIDIA RTX A6000", "memory": "48g"},
    ],
}


@pytest.fixture
def fake_primary(tmp_path, monkeypatch):
    path = tmp_path / "gpus.json"
    path.write_text(json.dumps(PRIMARY))
    monkeypatch.setenv("LABGPU_FAKE_NVML", str(path))
    monkeypatch.setenv("LABGPU_CLAIM_DIR", str(tmp_path / "claims"))
    hook = tmp_path / "libvgpu.so"
    hook.write_bytes(b"")
    return hook


def init_plugin(cls, hook, **cfg):
    p = cls({"hook_path": str(hook), **cfg}, {})
    asyncio.run(p.init())
    return p


def test_per_model_slots_through_real_init(fake_primary):
    p6000 = init_plugin(GpuSlotPlugin1, fake_primary, key="pro6000", model_pattern="*PRO 6000*")
    a6000 = init_plugin(GpuSlotPlugin2, fake_primary, key="a6000", model_pattern="*A6000*")
    assert p6000.is_fake and p6000.fraction_enforced
    assert asyncio.run(p6000.available_slots()) == {SlotName("pro6000.shares"): Decimal(2)}
    assert asyncio.run(a6000.available_slots()) == {SlotName("a6000.shares"): Decimal(1)}
    assert p6000.get_metadata()["human_readable_name"] == "RTX PRO 6000 Blackwell"
    # Distinct units: the WebUI names accelerator choices by display_unit.
    assert p6000.get_metadata()["display_unit"] == "PRO6000"
    assert a6000.get_metadata()["display_unit"] == "A6000"
    # The agent's affinity map looks devices up by device_name == plugin key.
    assert {d.device_name for d in asyncio.run(p6000.list_devices())} == {"pro6000"}
    alloc = asyncio.run(p6000.create_alloc_map()).allocate({SlotName("pro6000.shares"): Decimal("0.5")})
    args = asyncio.run(p6000.generate_docker_args(None, alloc))
    assert "HostConfig" not in args  # fake mode never attaches GPUs
    env = env_of(args)
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "49152m"
    assert env["LABGPU_DEVICE_UUIDS"].startswith("GPU-p6000-")
    measures = asyncio.run(p6000.gather_node_measures(None))
    assert {str(m.key) for m in measures} == {"pro6000_mem", "pro6000_util"}


def test_overlapping_plugins_are_refused(fake_primary):
    init_plugin(GpuSlotPlugin1, fake_primary, key="pro6000", model_pattern="*PRO 6000*")
    with pytest.raises(GpuClaimConflict):
        init_plugin(CUDAFracPlugin, fake_primary)  # would take every GPU


def test_unconfigured_slot_plugin_is_skipped(fake_primary):
    with pytest.raises(PluginNotConfigured):
        init_plugin(GpuSlotPlugin2, fake_primary)


def test_memory_bounds_split_same_model(tmp_path, monkeypatch):
    data = {"gpus": [
        {"uuid": "GPU-l", "name": "NVIDIA RTX PRO 5000 Blackwell", "memory": "72g"},
        {"uuid": "GPU-s", "name": "NVIDIA RTX PRO 5000 Blackwell", "memory": "48g"},
    ]}
    path = tmp_path / "g.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("LABGPU_FAKE_NVML", str(path))
    monkeypatch.setenv("LABGPU_CLAIM_DIR", str(tmp_path / "claims"))
    hook = tmp_path / "h.so"
    hook.write_bytes(b"")
    large = init_plugin(GpuSlotPlugin1, hook, key="pro5000l", model_pattern="*PRO 5000*", min_memory="60g")
    small = init_plugin(GpuSlotPlugin2, hook, key="pro5000", model_pattern="*PRO 5000*", max_memory="60g")
    assert [d.uuid for d in asyncio.run(large.list_devices())] == ["GPU-l"]
    assert [d.uuid for d in asyncio.run(small.list_devices())] == ["GPU-s"]


def test_lending_measures_per_session(fake_primary, tmp_path):
    import time
    status = tmp_path / "status.json"
    now = time.time()
    status.write_text(json.dumps({"updated_at": now, "gpus": [
        {"uuid": "GPU-p6000-1", "lent_job": 7, "lent_since": now - 600},
        {"uuid": "GPU-p6000-2", "lent_job": None, "lent_since": None},
    ]}))
    p = init_plugin(GpuSlotPlugin1, fake_primary, key="pro6000", model_pattern="*PRO 6000*",
                    spot_status_path=str(status))

    async def fake_gpus_of(container_ids):
        return {"c1": ["GPU-p6000-1"], "c2": ["GPU-p6000-2"], "c3": ["GPU-a6000"]}

    p._gpus_of = fake_gpus_of
    measures = {str(m.key): m for m in asyncio.run(p.gather_container_measures(None, ["c1", "c2", "c3"]))}
    lent = measures["pro6000_lent"].per_container
    assert (lent["c1"].value, lent["c1"].capacity) == (1, 1)
    assert (lent["c2"].value, lent["c2"].capacity) == (0, 1)
    assert "c3" not in lent  # the A6000 belongs to another plugin
    assert int(measures["pro6000_lent_since"].per_container["c1"].value) == int(now - 600)
    assert measures["pro6000_lent_since"].per_container["c1"].capacity == 1
    lendable = measures["pro6000_lendable"].per_container
    assert (lendable["c1"].value, lendable["c1"].capacity) == (0, 1)  # older status: no state

    status.write_text(json.dumps({"updated_at": now - 3600, "gpus": []}))  # stale file
    keys = {str(m.key) for m in asyncio.run(p.gather_container_measures(None, ["c1"]))}
    assert "pro6000_lent" not in keys


def test_spot_plugin_capacity_follows_the_monitor(fake_primary, tmp_path):
    import time

    from labgpu.accelerator.spot_plugin import POOL_DEVICE_ID, SpotSlotPlugin1

    status = tmp_path / "status.json"
    owner = init_plugin(GpuSlotPlugin1, fake_primary, key="pro6000", model_pattern="*PRO 6000*")
    spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(status), monitor_enabled="false")
    assert owner.enabled and spot.enabled  # the spot plugin claims no GPU
    slot = SlotName("pro6000-spot.shares")
    assert asyncio.run(spot.available_slots()) == {slot: Decimal(0)}  # no status yet: no room
    status.write_text(json.dumps({"updated_at": time.time(), "gpus": [
        {"uuid": "GPU-p6000-1", "state": "BUSY"},
        {"uuid": "GPU-p6000-2", "state": "LENDABLE", "lendable_memory": 80 * 2**30},
        {"uuid": "GPU-a6000", "state": "LENDABLE"},
    ]}))
    assert asyncio.run(spot.available_slots()) == {slot: Decimal(1)}
    [pool] = asyncio.run(spot.list_devices())
    assert pool.device_id == POOL_DEVICE_ID and pool.device_name == "pro6000-spot"
    # The allocation map is sized for every GPU of the model; the manager enforces the live count.
    amap = asyncio.run(spot.create_alloc_map())
    alloc = amap.allocate({slot: Decimal("0.5")})  # half of one GPU (SPEC 2.12)
    env = env_of(asyncio.run(spot.generate_docker_args(None, alloc)))
    assert env["LABGPU_SPOT"] == "1" and env["LABGPU_SPOT_SHARE"] == "0.5"
    assert env["LABGPU_SPOT_UUIDS"] == "GPU-p6000-1,GPU-p6000-2"
    # The lendable GPU is cuda:0 with half its spot capacity; the other one is capped at 1 MiB.
    assert env["LABGPU_SPOT_PIECES"] == "GPU-p6000-2:0.5" and env["LABGPU_SPOT_UNIT"] == "1"
    assert "LABGPU_SPOT_GPU" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-p6000-2"  # only the chosen GPU
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "40960m"
    assert env["LABGPU_SPOT_CAP"] == "40960"  # what the monitor compares with share x capacity
    assert env["CUDA_DEVICE_MEMORY_LIMIT_1"] == "1m"
    assert asyncio.run(spot.get_hooks("ubuntu22.04", "x86_64")) == [fake_primary]
    # cuda-checkpoint goes into the container read-only for the monitor's `docker exec` (SPEC 2.13).
    tool = tmp_path / "cuda-checkpoint"
    tool.write_bytes(b"")
    spot.cuda_checkpoint = tool
    (tmp_path / "work").mkdir()
    mounts = {
        str(m.dst_path): m
        for m in asyncio.run(spot.generate_mounts(tmp_path / "config" / "pro6000-spot", alloc))
    }
    assert (tmp_path / "work" / ".labgpu-browser" / "pro6000-spot").is_file()
    tool_mount = mounts["/opt/labgpu/cuda-checkpoint"]
    py_mount = mounts["/opt/labgpu/python"]
    sh_mount = mounts["/etc/profile.d/labgpu-spot.sh"]
    # SPEC 1.14: xdg-open through the session's VS Code, per plugin key.
    assert (mounts["/opt/labgpu/browser-pro6000-spot"].src_path / "xdg-open").is_file()
    assert mounts["/etc/profile.d/labgpu-browser-pro6000-spot.sh"].src_path.is_file()
    assert env["BROWSER"] == "/opt/labgpu/browser-pro6000-spot/xdg-open"
    assert str(sh_mount.dst_path) == "/etc/profile.d/labgpu-spot.sh" and sh_mount.src_path.is_file()
    assert (tool_mount.src_path, str(tool_mount.dst_path)) == (tool, "/opt/labgpu/cuda-checkpoint")
    assert str(py_mount.dst_path) == "/opt/labgpu/python"
    assert (py_mount.src_path / "sitecustomize.py").is_file()
    assert env["PYTHONPATH"] == "/opt/labgpu/python" and env["LABGPU_SPOT_OOM_SIGNAL"] == "44"
    assert asyncio.run(spot.generate_mounts(tmp_path, {})) == []
    meta = spot.get_metadata()
    assert meta["slot_name"] == "pro6000-spot.shares" and meta["display_unit"] == "PRO6000-SPOT"
    assert meta["number_format"]["round_length"] == 2
    assert meta["human_readable_name"] == "PRO6000 Spot"
    assert asyncio.run(spot.generate_docker_args(None, {})) == {}


def test_spot_plugin_reports_each_spot_sessions_state(fake_primary, tmp_path):
    import time

    from labgpu.accelerator.spot_plugin import SpotSlotPlugin1

    status = tmp_path / "status.json"
    now = time.time()
    status.write_text(json.dumps({"updated_at": now, "gpus": [], "spot_sessions": {
        "s1s1s1s1s1s1": {"state": "parked", "gpu": "GPU-p6000-1", "since": now - 300},
        "s2s2s2s2s2s2": {"state": "running", "gpu": "GPU-p6000-2", "since": now - 60},
    }}))
    spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(status), monitor_enabled="false")
    s1, s2, s3 = "s1s1s1s1s1s1" + "0" * 52, "s2s2s2s2s2s2" + "0" * 52, "s3" * 32

    async def fake_uuids_of(container_ids):
        return {s1: ["GPU-p6000-1", "GPU-p6000-2"], s2: ["GPU-p6000-1", "GPU-p6000-2"], s3: []}

    spot._spot_uuids_of = fake_uuids_of
    measures = {str(m.key): m for m in asyncio.run(spot.gather_container_measures(None, [s1, s2, s3]))}
    state = measures["pro6000-spot_spot_state"].per_container
    assert (state[s1].value, state[s1].capacity) == (4, 1) and state[s2].value == 1 and s3 not in state
    assert int(measures["pro6000-spot_spot_since"].per_container[s1].value) == int(now - 300)

    status.write_text(json.dumps({"updated_at": now - 3600, "gpus": []}))  # stale: report nothing
    assert asyncio.run(spot.gather_container_measures(None, [s1])) == []


def test_spot_plugin_pool_mode_allows_more_sessions_than_gpus(fake_primary, tmp_path):
    import time

    from labgpu.accelerator.spot_plugin import SpotSlotPlugin1

    status = tmp_path / "status.json"
    monitor = {"pool": {"enabled": "true", "cpu_cores": "1", "mem_gib": "1", "overcommit_max_sessions": "6"}}
    spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(status), monitor_enabled="false", monitor=monitor)
    slot = SlotName("pro6000-spot.shares")
    assert spot.pool is not None
    assert asyncio.run(spot.available_slots()) == {slot: Decimal(0)}  # no status: none (fail safe)
    status.write_text(json.dumps({"updated_at": time.time(), "gpus": [  # both GPUs are the owners'
        {"uuid": "GPU-p6000-1", "state": "BUSY"}, {"uuid": "GPU-p6000-2", "state": "BUSY"},
    ]}))
    assert asyncio.run(spot.available_slots()) == {slot: Decimal(6)}  # not 0 and not the GPU count
    amap = asyncio.run(spot.create_alloc_map())
    allocs = [amap.allocate({slot: Decimal("1")}) for _ in range(6)]  # six sessions on two GPUs
    env = env_of(asyncio.run(spot.generate_docker_args(None, allocs[0])))
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "1m"  # nothing can host it now: hard cap, no reservation
    # Off by default: the same plugin without the pool reports the number of GPUs that can host spots.
    plain = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                        spot_status_path=str(status), monitor_enabled="false")
    assert plain.pool is None and asyncio.run(plain.available_slots()) == {slot: Decimal(0)}


def _lendable_status(tmp_path, spot_shares=(0.0, 0.0)):
    import time

    path = tmp_path / "status.json"
    path.write_text(json.dumps({"updated_at": time.time(), "gpus": [
        {"uuid": f"GPU-p6000-{i + 1}", "state": "LENDABLE", "lendable_memory": 80 * 2**30,
         "spot_share": share, "spot_capacity": 80 * 2**30}
        for i, share in enumerate(spot_shares)
    ]}))
    return path


def test_spot_request_over_one_gpu_is_cut_into_pieces(fake_primary, tmp_path):
    from labgpu.accelerator.spot_plugin import SpotSlotPlugin1

    status = _lendable_status(tmp_path)
    spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(status), monitor_enabled="false")
    slot = SlotName("pro6000-spot.shares")
    amap = asyncio.run(spot.create_alloc_map())
    env = env_of(asyncio.run(spot.generate_docker_args(None, amap.allocate({slot: Decimal("1.5")}))))
    # unit 1.0: 1.0 + 0.5, each piece on its own GPU, largest share first as cuda:0
    assert env["LABGPU_SPOT_PIECES"] == "GPU-p6000-1:1,GPU-p6000-2:0.5"
    assert env["LABGPU_SPOT_SHARE"] == "1.5" and env["LABGPU_SPOT_UNIT"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-p6000-1,GPU-p6000-2"
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "81920m" and env["CUDA_DEVICE_MEMORY_LIMIT_1"] == "40960m"
    assert env["LABGPU_SPOT_CAPS"] == "81920,40960" and env["LABGPU_SPOT_UUIDS"] == "GPU-p6000-1,GPU-p6000-2"
    assert "CUDA_DEVICE_MEMORY_LIMIT_2" not in env  # the model has no other GPU here


def test_spot_unit_pieces_merge_on_one_gpu_and_the_rest_stay_attached(fake_primary, tmp_path):
    from labgpu.accelerator.spot_plugin import SpotSlotPlugin1

    status = _lendable_status(tmp_path, spot_shares=(0.5, 0.0))
    spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(status), monitor_enabled="false", unit="0.25")
    assert spot.unit == Decimal("0.25")
    amap = asyncio.run(spot.create_alloc_map())
    env = env_of(asyncio.run(spot.generate_docker_args(None, amap.allocate({SlotName("pro6000-spot.shares"): Decimal("0.5")}))))
    # two 0.25 pieces both fit GPU 1 (0.5 left, the fullest fit): one merged piece of 0.5
    assert env["LABGPU_SPOT_PIECES"] == "GPU-p6000-1:0.5" and env["LABGPU_SPOT_UNIT"] == "0.25"
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-p6000-1"
    assert env["CUDA_DEVICE_MEMORY_LIMIT_0"] == "40960m" and env["CUDA_DEVICE_MEMORY_LIMIT_1"] == "1m"


def test_bad_spot_unit_falls_back_to_one(fake_primary, tmp_path):
    from labgpu.accelerator.spot_plugin import SpotSlotPlugin1

    for bad in ("0", "1.5", "0.333", "abc", "-1"):
        spot = init_plugin(SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                           spot_status_path=str(tmp_path / "s.json"), monitor_enabled="false", unit=bad)
        assert spot.unit == Decimal(1), bad


def test_spot_plugin_without_local_gpus_starts_no_monitor_and_no_pool(fake_primary, tmp_path, monkeypatch):
    """SPEC 2.13: a gpu_spot_N whose model this node lacks never runs the node on its settings."""
    from labgpu.accelerator import spot_plugin
    from labgpu.accelerator.spot_plugin import SpotSlotPlugin4

    started = []
    monkeypatch.setattr(spot_plugin.LabGpuSpotPlugin, "_start_monitor", lambda self, *a: started.append(self))
    monitor = {"pool": {"enabled": "true", "cpu_cores": "1", "mem_gib": "1", "overcommit_max_sessions": "6"}}
    spot = init_plugin(SpotSlotPlugin4, fake_primary, key="h100-spot", model_pattern="*H100*",
                       spot_status_path=str(tmp_path / "s.json"), monitor=monitor)
    assert spot.pool is None and started == []
    mine = init_plugin(spot_plugin.SpotSlotPlugin1, fake_primary, key="pro6000-spot", model_pattern="*PRO 6000*",
                       spot_status_path=str(tmp_path / "s.json"), monitor=monitor)
    assert mine.pool is not None and started == [mine]
