import json
import os

import pytest

from labgpu.nvml import FakeNvmlReader, NvmlError, open_reader
from labgpu.selection import GpuClaimConflict, GpuSelector, claim_gpus, key_label, model_matches, validate_key
from labgpu.sizes import GiB

PRIMARY = {
    "driver": "fake",
    "gpus": [
        {"uuid": "GPU-p5000-72", "name": "NVIDIA RTX PRO 5000 Blackwell", "memory": "72g"},
        {"uuid": "GPU-p6000-1", "name": "NVIDIA RTX PRO 6000 Blackwell", "memory": "96g"},
        {"uuid": "GPU-p6000-2", "name": "NVIDIA RTX PRO 6000 Blackwell", "memory": "96g",
         "processes": [{"pid": 7, "mem": "4g", "sm": 30, "container": "c" * 64},
                       {"pid": 8, "mem": "200m", "name": "Xorg"}]},
        {"uuid": "GPU-a6000", "name": "NVIDIA RTX A6000", "memory": "48g"},
    ],
}


def test_selector_by_model_and_memory():
    pro5000_large = GpuSelector.from_config({"model_pattern": "*PRO 5000*", "min_memory": "60g"})
    pro5000_small = GpuSelector.from_config({"model_pattern": "*pro 5000*", "max_memory": "60g"})
    assert pro5000_large.matches("NVIDIA RTX PRO 5000 Blackwell", 72 * GiB)
    assert not pro5000_large.matches("NVIDIA RTX PRO 5000 Blackwell", 48 * GiB)
    assert pro5000_small.matches("NVIDIA RTX PRO 5000 Blackwell", 48 * GiB)
    assert not pro5000_small.matches("NVIDIA RTX PRO 6000 Blackwell", 48 * GiB)
    both = GpuSelector.from_config({"model_pattern": "*A6000*, *PRO 6000*", "device_mask": "GPU-x"})
    assert both.matches("NVIDIA RTX A6000", GiB) and both.matches("NVIDIA RTX PRO 6000", GiB)
    assert not both.matches("NVIDIA RTX A6000", GiB, "GPU-x")
    assert GpuSelector().matches("anything", 1)


def test_validate_key():
    assert validate_key("pro6000") == "pro6000"
    for key in ("cuda-pro6000", "cuda-pro5000-72", "cuda-pro5000-spot"):  # SPEC 1.11 naming
        assert validate_key(key) == key
    for bad in ("PRO6000", "a.b", "", "cpu", "-x"):
        with pytest.raises(ValueError):
            validate_key(bad)


def test_claims_detect_overlap_within_process(tmp_path):
    claim_gpus(["GPU-a", "GPU-b"], "gpu_slot_1", tmp_path)
    claim_gpus(["GPU-a"], "gpu_slot_1", tmp_path)  # re-claim by the same plugin is fine
    with pytest.raises(GpuClaimConflict):
        claim_gpus(["GPU-b"], "gpu_slot_2", tmp_path)
    # A file left by a previous agent process is stale and gets overwritten.
    (tmp_path / "GPU-c").write_text("999999999:gpu_slot_3")
    claim_gpus(["GPU-c"], "gpu_slot_2", tmp_path)
    assert (tmp_path / "GPU-c").read_text() == f"{os.getpid()}:gpu_slot_2"


def test_fake_reader(tmp_path, monkeypatch):
    path = tmp_path / "gpus.json"
    path.write_text(json.dumps(PRIMARY))
    reader = FakeNvmlReader(path)
    gpus = reader.list_gpus()
    assert [g.uuid for g in gpus][:2] == ["GPU-p5000-72", "GPU-p6000-1"]
    snap = reader.snapshot(2)
    assert snap.used_memory == 4 * GiB + 200 * 2**20 and snap.processes[0].sm_util == 30
    assert snap.processes[1].name == "Xorg"
    assert reader.container_of_pids([7, 8, 9]) == {7: "c" * 64, 8: None, 9: None}
    # The file is re-read on every call so tests can change it live.
    data = json.loads(path.read_text())
    data["gpus"][0]["fail"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(NvmlError):
        reader.snapshot(0)
    monkeypatch.setenv("LABGPU_FAKE_NVML", str(path))
    assert open_reader().is_fake


def test_model_matches():
    assert model_matches("NVIDIA RTX A6000", ("*A6000*",))
    assert not model_matches("NVIDIA RTX A6000", ("*PRO 6000*",))


def test_key_label_is_node_independent():
    assert key_label("cuda-pro5000-72-spot") == "PRO5000-72"
    assert key_label("cuda-pro5000-spot") == "PRO5000"
    assert key_label("cuda-a6000") == "A6000"


def test_b300_model_matching_and_labels():
    # SPEC 1.11.1: "*B300*" must pick every plausible NVML name and nothing else.
    for name in ("NVIDIA B300 SXM6 AC", "NVIDIA B300", "NVIDIA B300 SXM6"):
        assert model_matches(name, ("*B300*",))
    for name in ("NVIDIA RTX PRO 6000 Blackwell", "NVIDIA RTX PRO 5000 Blackwell", "NVIDIA RTX A6000"):
        assert not model_matches(name, ("*B300*",))
    for pattern in ("*PRO 6000*", "*PRO 5000*", "*A6000*"):
        assert not model_matches("NVIDIA B300 SXM6 AC", (pattern,))
    assert validate_key("cuda-b300") == "cuda-b300" and validate_key("cuda-b300-spot")
    assert key_label("cuda-b300") == "B300" and key_label("cuda-b300-spot") == "B300"
    selector = GpuSelector.from_config({"model_pattern": "*B300*"})
    assert selector.matches("NVIDIA B300 SXM6 AC", 275 * GiB)


def test_slot_and_spot_5_classes_kept_but_not_registered():
    import tomllib
    from pathlib import Path

    eps = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["entry-points"]["backendai_accelerator_v21"]
    # B300 was returned (SPEC 1.11.1): the classes stay, the entry points are not registered.
    assert "gpu_slot_5" not in eps and "gpu_spot_5" not in eps
    # Source text only: the plugin modules need ai.backend.* to import (pure tests must not).
    accelerator = Path(__file__).parent.parent / "src" / "labgpu" / "accelerator"
    assert 'class GpuSlotPlugin5(LabGpuPlugin):\n    entry_name = "gpu_slot_5"' in (
        accelerator / "plugin.py").read_text(encoding="utf-8")
    assert 'class SpotSlotPlugin5(LabGpuSpotPlugin):\n    entry_name = "gpu_spot_5"' in (
        accelerator / "spot_plugin.py").read_text(encoding="utf-8")
    assert "GpuSlotPlugin5" in (accelerator / "gpu_slot.py").read_text(encoding="utf-8")
    assert "SpotSlotPlugin5" in (accelerator / "gpu_spot.py").read_text(encoding="utf-8")
