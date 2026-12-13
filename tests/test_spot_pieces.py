"""Spot requests above one GPU: pieces, per-piece placement, env, and per-piece reclaim (SPEC 2.12)."""

from decimal import Decimal
from pathlib import Path

from labgpu.sizes import GiB
from labgpu.spot.config import Config, ControllerConfig, IdleConfig, SpotConfig
from labgpu.spot.daemon import Controller
from labgpu.spot.docker import OwnerContainer, SpotContainer, parse_pieces, parse_spot
from labgpu.spot import ckpt
from labgpu.spotstatus import (
    PiecePlacement,
    format_share,
    merge_placements,
    parse_status,
    pick_spot_pieces,
    piece_env,
    split_pieces,
)
from labgpu.nvml import GpuInfo

from test_spot_move import FakeCkpt, FakeGpus, FakeSessions, Inline, P6K

D = Decimal
OWNER, SPOT = "o" * 64, "s" * 64


# ---- cutting a request into pieces ----

def test_split_pieces_by_unit():
    assert split_pieces(D("1.5"), D("1")) == [D("1"), D("0.5")]
    assert split_pieces(D("1.5"), D("0.5")) == [D("0.5")] * 3
    assert split_pieces(D("2"), D("1")) == [D("1"), D("1")]
    assert split_pieces(D("0.3"), D("1")) == [D("0.3")]
    assert split_pieces(D("0.75"), D("0.5")) == [D("0.5"), D("0.25")]
    assert split_pieces(D("1"), D("0.25")) == [D("0.25")] * 4
    assert split_pieces(D("1.5"), D("0")) == [D("1"), D("0.5")]  # bad unit: 1.0
    assert split_pieces(D("1.5"), D("2")) == [D("1"), D("0.5")]
    assert split_pieces(D("0"), D("1")) == []
    assert all(isinstance(p, Decimal) for p in split_pieces(D("2.75"), D("0.5")))


def test_format_share_is_plain_decimal_text():
    assert [format_share(D(x)) for x in ("0.50", "1.0", "10", "1.25")] == ["0.5", "1", "10", "1.25"]


# ---- choosing a GPU per piece ----

def status_of(*gpus):
    import json

    return parse_status(json.dumps({"updated_at": 100, "gpus": [
        {"uuid": u, "state": state, "spot_share": share, "spot_capacity": cap}
        for u, state, share, cap in gpus
    ]}), 110)


def test_pieces_are_placed_largest_first_each_seeing_the_earlier_ones():
    status = status_of(("A", "LENDABLE", 0, 100), ("B", "LENDABLE", 0, 200), ("C", "LENT", 0.5, 50))
    placed = pick_spot_pieces(["A", "B", "C"], status, [D("0.5"), D("1")])
    # 1.0 first: the empty GPU with more capacity (B); then 0.5: C is half full, the fullest fit
    assert [(p.uuid, p.share, p.cap) for p in placed] == [("B", D("1"), 200), ("C", D("0.5"), 25)]


def test_second_piece_does_not_reuse_the_room_the_first_took():
    status = status_of(("A", "LENDABLE", 0, 100), ("B", "LENDABLE", 0, 100))
    placed = pick_spot_pieces(["A", "B"], status, [D("1"), D("1")])
    assert sorted(p.uuid for p in placed) == ["A", "B"]


def test_pieces_that_fit_one_gpu_merge_into_one_share():
    status = status_of(("A", "LENDABLE", 0, 100), ("B", "LENDABLE", 0, 90))
    placed = pick_spot_pieces(["A", "B"], status, [D("0.5")] * 3)
    merged = merge_placements(placed)
    assert [(p.uuid, p.share, p.cap) for p in merged] == [("A", D("1"), 100), ("B", D("0.5"), 45)]


def test_piece_with_no_room_goes_to_the_roomiest_gpu_with_what_is_left():
    status = status_of(("A", "LENT", 0.6, 100), ("B", "LENT", 0.7, 100))
    [p] = pick_spot_pieces(["A", "B"], status, [D("0.5")])
    assert (p.uuid, p.share, p.requested, p.cap) == ("A", D("0.4"), D("0.5"), 40)


def test_no_hosting_gpu_and_unknown_status():
    assert pick_spot_pieces(["A"], status_of(("A", "BUSY", 0, 0)), [D("1")]) == [PiecePlacement("", D(0), D(1), 0)]
    assert pick_spot_pieces(["A"], None, [D("1")]) == [PiecePlacement("", D(0), D(1), 0)]


def test_recently_handed_out_shares_count_as_taken():
    status = status_of(("A", "LENDABLE", 0, 100), ("B", "LENDABLE", 0, 100))
    [p] = pick_spot_pieces(["A", "B"], status, [D("1")], taken={"A": 0.5})
    assert p.uuid == "B"


def test_piece_env_lists_only_held_gpus_then_blocks_the_rest():
    placed = [PiecePlacement("B", D("1"), D("1"), 2 << 30), PiecePlacement("A", D("0.5"), D("0.5"), 1 << 30)]
    env = piece_env(placed, ["A", "B", "C"], D("1"), D("1.5"))
    assert env["CUDA_VISIBLE_DEVICES"] == "B,A"
    assert env["LABGPU_SPOT_PIECES"] == "B:1,A:0.5"
    assert (env["LABGPU_SPOT_SHARE"], env["LABGPU_SPOT_UNIT"]) == ("1.5", "1")
    assert [env[f"CUDA_DEVICE_MEMORY_LIMIT_{i}"] for i in range(3)] == ["2048m", "1024m", "1m"]
    assert env["LABGPU_SPOT_CAP"] == "2048" and env["LABGPU_SPOT_CAPS"] == "2048,1024"


# ---- what the monitor reads back ----

def inspect_of(*env):
    return {"Id": SPOT, "State": {"Pid": 7}, "Config": {"Env": ["LABGPU_SPOT=1", "LABGPU_SPOT_UUIDS=A,B,C", *env]}}


def test_parse_spot_reads_pieces():
    s = parse_spot(inspect_of("LABGPU_SPOT_PIECES=B:1,A:0.5", "LABGPU_SPOT_SHARE=1.5", "LABGPU_SPOT_CAPS=2048,1024"))
    assert s.pieces == (("B", 1.0), ("A", 0.5)) and s.held_pieces() == s.pieces
    assert s.share == 1.5 and s.gpu == "B" and s.caps == (2048 << 20, 1024 << 20)
    assert s.cap_of("A") == 1024 << 20 and s.cap_of("C") == 0


def test_old_session_with_gpu_and_share_is_one_piece():
    s = parse_spot(inspect_of("LABGPU_SPOT_GPU=A", "LABGPU_SPOT_SHARE=0.5", "LABGPU_SPOT_CAP=100"))
    assert s.pieces == () and s.held_pieces() == (("A", 0.5),) and s.share == 0.5 and s.gpu == "A"
    assert s.cap_of("A") == 100 << 20
    assert parse_spot(inspect_of()).held_pieces() == ()  # nothing known: no piece


def test_parse_pieces_skips_malformed_entries():
    assert parse_pieces("A:0.5,bad,B:x,C:2,:1,D:1") == (("A", 0.5), ("D", 1.0))
    assert parse_pieces(None) == ()


def test_spot_env_file_round_trips_pieces_and_limits():
    text = ckpt.spot_env(["B", "A", "C"], [10 << 30, 1 << 20, 1 << 20], visible=2, shares=[1.0, 0.5])
    assert text.splitlines() == [
        "CUDA_VISIBLE_DEVICES=B,A", "LABGPU_SPOT_GPU=B", "LABGPU_SPOT_PIECES=B:1,A:0.5",
        "CUDA_DEVICE_MEMORY_LIMIT_0=10240m", "CUDA_DEVICE_MEMORY_LIMIT_1=1m", "CUDA_DEVICE_MEMORY_LIMIT_2=1m",
    ]
    env = ckpt.parse_spot_env(text)
    assert env.gpus == ("B", "A") and env.limited == ("A",) and env.shares == (("B", 1.0), ("A", 0.5))
    # a file written by the one-GPU monitor
    old = ckpt.parse_spot_env("CUDA_VISIBLE_DEVICES=GPU-1\nLABGPU_SPOT_GPU=GPU-1\nCUDA_DEVICE_MEMORY_LIMIT_0=1m\n")
    assert old == ckpt.SpotEnv(("GPU-1",), ("GPU-1",), ())


def test_place_sets_one_limit_per_held_gpu_and_blocks_the_others():
    calls = []
    ckpt.place("c1", 4242, order=["B", "A", "C"], sizes=[10 << 30, 5 << 30], shares=[1.0, 0.5],
               run=lambda cid, *argv, user: calls.append(argv) or "",
               identify=lambda p: ckpt.ProcIdentity(17, "1100:1200"))
    [argv] = calls
    assert eval(argv[6]) == [(0, 10 << 30), (1, 5 << 30), (2, 1 << 20)]
    assert argv[9].splitlines()[:3] == ["CUDA_VISIBLE_DEVICES=B,A", "LABGPU_SPOT_GPU=B", "LABGPU_SPOT_PIECES=B:1,A:0.5"]


def test_oom_lowers_only_the_given_limits(monkeypatch):
    monkeypatch.setattr(ckpt, "_exists", lambda pid: True)
    calls = []
    ckpt.raise_oom("c1", [4242], order=["B", "A", "C"], reason="r", limits=[10 << 30, 1 << 20, 1 << 20],
                   visible=2, shares=[1.0, 0.5], run=lambda cid, *argv, user: calls.append(argv) or "",
                   identify=lambda p: ckpt.ProcIdentity(17, "1100:1200"))
    [argv] = calls
    assert eval(argv[6]) == [(0, 10 << 30), (1, 1 << 20), (2, 1 << 20)]
    assert "CUDA_VISIBLE_DEVICES=B,A" in argv[9] and "CUDA_DEVICE_MEMORY_LIMIT_0=10240m" in argv[9]


# ---- the monitor, piece by piece ----

class Ck(FakeCkpt):
    def raise_oom(self, cid, pids, order, reason, limits=None, shares=()):
        self.calls.append(("oom", tuple(pids), tuple(order), tuple(limits or ()), tuple(shares)))


def make(tmp_path: Path, procs, pieces, handler=True, gone=()):
    gpus = [GpuInfo(i, f"GPU-{i}", P6K, 96 * GiB, f"0:{i}") for i in range(4)]
    owner = OwnerContainer(OWNER, 0, ("GPU-0", "GPU-1"))
    spot = SpotContainer(
        SPOT, 0, tuple(g.uuid for g in gpus), gpu=pieces[0][0], share=sum(sh for _, sh in pieces),
        pieces=tuple(pieces), user="1000:1000",
    )
    cfg = Config(
        controller=ControllerConfig(state_dir=tmp_path),
        idle=IdleConfig(idle_minutes=1, owner_cpu_threshold=0),
        spot=SpotConfig(oom_grace_seconds=10),
    )
    ck = Ck()
    c = Controller(cfg, FakeGpus(gpus, procs), FakeSessions([owner], [spot]), checkpointer=ck, workers=Inline(),
                   handler_check=lambda pid: handler, pid_check=lambda pid, cid: pid not in gone)
    c.start()
    return c, ck


def settle(c, procs):
    """Both owner GPUs idle for a minute, so they are lendable; GPU-2 free, GPU-3 free."""
    for t in (0, 30, 61, 70):
        c.tick(t)


def test_only_the_piece_on_the_reclaimed_gpu_moves(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 1.0)])
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))  # the piece on GPU-0
    procs[1].append((21, 10 * GiB, 90, SPOT))  # the piece on GPU-1 (a separate process)
    c.tick(80)
    assert ck.calls == []  # both GPUs are lent
    procs[0][0] = (10, 4 * GiB, 80, OWNER)  # the owner comes back to GPU-0 only
    c.tick(90)
    moves = [call for call in ck.calls if call[0] == "move"]
    assert moves in ([("move", (20,), "GPU-0", "GPU-2")], [("move", (20,), "GPU-0", "GPU-3")])
    dst = moves[0][3]
    place = [call for call in ck.calls if call[0] == "place"]
    # CUDA order keeps its indexes: index 0 is now dst, index 1 is still GPU-1; GPU-0 follows at 1 MiB
    assert place[0][2][:2] == (dst, "GPU-1") and "GPU-0" in place[0][2][2:]
    sizes = place[0][3]
    assert sizes[0] > 40 * GiB and sizes[0] <= 48 * GiB and sizes[1] > 80 * GiB  # 0.5 and 1.0 of the capacity
    procs[0].pop()  # moved: the process is on dst now
    procs[int(dst[-1])] = [(20, 10 * GiB, 90, SPOT)]
    c.tick(95)  # records the move
    assert c.received[SPOT] == [(dst, 0.5), ("GPU-1", 1.0)]
    assert c.assigned[SPOT] == dst and c.gated[SPOT] == ",".join(sorted([dst, "GPU-1"]))
    assert not any(call[0] == "park" for call in ck.calls)


def test_piece_without_a_target_gets_the_error_on_its_own_gpu_only(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)],
             2: [(12, GiB, 50, None)], 3: [(13, GiB, 50, None)]}  # nowhere to go
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))
    procs[1].append((21, 10 * GiB, 90, SPOT))
    c.tick(80)
    procs[0][0] = (10, 4 * GiB, 80, OWNER)
    c.tick(90)
    [oom] = ck.calls
    assert oom[:2] == ("oom", (20,))  # not pid 21: its GPU is still lent
    assert oom[3][0] == 1 << 20 and oom[3][1] > 1 << 20  # only index 0 drops to 1 MiB
    assert oom[4] == (0.5, 0.5)
    assert c.limited_gpus[SPOT] == {"GPU-0"} and c.oomed == {(SPOT, "GPU-0"): 90}
    c.tick(95)
    assert len(ck.calls) == 1  # the grace period
    c.tick(101)
    assert ck.calls[-1] == ("park", (20,)) and 21 not in ck.calls[-1][1]


def test_unready_process_is_parked_alone_and_only_its_piece_closes(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)],
             2: [(12, GiB, 50, None)], 3: [(13, GiB, 50, None)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)], handler=False)
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))
    procs[1].append((21, 10 * GiB, 90, SPOT))
    c.tick(80)
    procs[0][0] = (10, 4 * GiB, 80, OWNER)
    c.tick(90)
    assert [call for call in ck.calls if call[0] == "park"] == [("park", (20,))]
    procs[0].pop()  # checkpointed
    c.tick(95)
    assert list(c.parked) == [(SPOT, "GPU-0")] and c.parked[SPOT, "GPU-0"].spot.share == 0.5
    assert c.parked[SPOT, "GPU-0"].spot.others == ("GPU-1",)
    assert c.gated[SPOT] == "GPU-1"  # the parked piece's GPU is closed, the other piece's stays open
    c.write_status(tmp_path / "status.json", 95)
    import json
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["parked"] == [{"container": SPOT[:12], "from": "GPU-0", "since": 90}]
    spots = {g["uuid"]: g["spots"] for g in status["gpus"]}
    assert [s["share"] for s in spots["GPU-1"]] == [0.5]  # the piece's share, not the session's total


def test_process_on_two_gpus_is_parked_whole_when_one_is_reclaimed(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)],
             2: [(12, GiB, 50, None)], 3: [(13, GiB, 50, None)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)], handler=False)
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))
    procs[1].append((20, 10 * GiB, 90, SPOT))  # one process, two GPUs
    c.tick(80)
    procs[0][0] = (10, 4 * GiB, 80, OWNER)
    c.tick(90)
    assert [call for call in ck.calls if call[0] == "park"] == [("park", (20,))]
    procs[0].pop(), procs[1].pop()
    c.tick(95)
    record = c.parked[SPOT, "GPU-0"]
    assert record.spot.span == ("GPU-1",) and record.pids == (20,)
    assert c.gated[SPOT] == ""  # both pieces' GPUs are closed while it is parked
    # it comes back only when GPU-1 can host spots too, and GPU-0 is replaced by a free GPU
    procs[2] = []
    for t in (100, 160, 170):
        c.tick(t)
    restores = [call for call in ck.calls if call[0] == "restore"]
    assert restores and restores[0][2] == "GPU-0" and restores[0][3] in ("GPU-2",)


def test_move_of_a_process_spanning_a_dead_gpu_parks_instead(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))
    procs[1].append((20, 10 * GiB, 90, SPOT))
    c.tick(80)
    procs[0][0] = (10, 4 * GiB, 80, OWNER)
    procs[1][0] = (11, 4 * GiB, 80, OWNER)  # both owners are back, GPU-2/3 are free
    c.tick(90)
    # GPU-0 has a target (GPU-2), but the process also sits on GPU-1, which cannot host: parked whole
    assert [call[0] for call in ck.calls] == ["park"]


def test_using_a_gpu_that_got_no_piece_is_held(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)], 2: []}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    settle(c, procs)
    procs[2].append((20, GiB, 50, SPOT))  # GPU-2 was not given
    c.tick(80)
    assert ck.calls == [("park", (20,))]
    c.tick(85)
    assert SPOT in c.held


def test_both_received_gpus_are_fine_for_one_session(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    settle(c, procs)
    procs[0].append((20, 10 * GiB, 90, SPOT))
    procs[1].append((20, 10 * GiB, 90, SPOT))
    for t in (80, 85, 90):
        c.tick(t)
    assert [call for call in ck.calls if call[0] not in ("gate",)] == []  # no OOM for a multi-GPU spot


def test_monitor_restart_recovers_the_pieces_from_the_env_file(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    ck.spot_env = ckpt.spot_env(["GPU-3", "GPU-1", "GPU-0", "GPU-2"], [1 << 20] + [10 << 30] + [1 << 20] * 2,
                                visible=2, shares=[0.5, 0.5])
    c.tick(0)
    assert c.received[SPOT] == [("GPU-3", 0.5), ("GPU-1", 0.5)]
    assert c.limited_gpus[SPOT] == {"GPU-3"} and c.assigned[SPOT] == "GPU-3"


def test_state_survives_a_restart_per_piece(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    c.tick(0)
    c.received[SPOT] = [("GPU-2", 0.5), ("GPU-1", 0.5)]
    c.caps[SPOT] = {"GPU-2": 5 << 30}
    c.limited_gpus[SPOT] = {"GPU-1"}
    c._save_state(1)
    c2, _ = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    c2.tick(2)
    assert c2.received[SPOT] == [("GPU-2", 0.5), ("GPU-1", 0.5)]
    assert c2.caps[SPOT] == {"GPU-2": 5 << 30} and c2.limited_gpus[SPOT] == {"GPU-1"}


def test_idle_piece_is_rehomed_alone_when_its_gpu_is_reclaimed(tmp_path):
    procs = {0: [(10, 4 * GiB, 0, OWNER)], 1: [(11, 4 * GiB, 0, OWNER)]}
    c, ck = make(tmp_path, procs, [("GPU-0", 0.5), ("GPU-1", 0.5)])
    settle(c, procs)  # the session has no GPU process: both pieces are idle and hold their shares
    c.write_status(tmp_path / "status.json", 70)
    import json
    gpus = {g["uuid"]: g for g in json.loads((tmp_path / "status.json").read_text())["gpus"]}
    assert gpus["GPU-0"]["spot_share"] == 0.5 and gpus["GPU-1"]["spots"][0]["idle"] is True
    procs[0][0] = (10, 4 * GiB, 80, OWNER)  # the owner is back on GPU-0
    c.tick(80)
    [place] = [call for call in ck.calls if call[0] == "place_as"]
    assert place[2][0] in ("GPU-2", "GPU-3") and place[2][1] == "GPU-1" and len(place[3]) == 2
    assert place[3][1] > 1 << 20  # the other piece keeps its limit
    c.tick(85)
    assert c.received[SPOT][1] == ("GPU-1", 0.5) and c.received[SPOT][0][0] == place[2][0]
    assert c.gated[SPOT] == ",".join(sorted([place[2][0], "GPU-1"]))
