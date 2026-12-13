"""
Where each spot session's pieces should run (SPEC 2.12). Pure: no NVML, Docker, or cuda-checkpoint.

A spot session holds one or more pieces, each a share (0 < share <= 1) of one GPU; pieces on the
same GPU are merged, so it holds at most one piece per GPU. Everything below is per piece.

Rules:
- A GPU hosts spot pieces up to a total share of 1; over that, the latest arrivals leave.
- A piece may stay only on a GPU whose verdict is LENT without `must_reclaim`.
- Otherwise it moves to a GPU of the same model among the GPUs attached to the session that is
  LENDABLE or LENT without `must_reclaim` and has room for its share (the fullest one that fits,
  so whole GPUs stay free for larger shares), and that is not another GPU the session holds a
  piece on (the device map would swap the two). Only the processes on the reclaimed GPU are
  moved, and only that GPU is remapped.
- With no such GPU (user decision, nothing is ever killed), the processes using the reclaimed GPU
  (the whole process, when it spans several GPUs):
  - a program that installed the out-of-memory handler gets torch.OutOfMemoryError right away
    (`Oom`: that piece's GPU memory limit drops to 1 MiB and a signal raises the error). If it is
    still on the GPU `oom_grace` seconds later it is parked, so it never keeps holding the owner's GPU;
  - any other program is parked at once (checkpointed off the GPU, no error).
  A parked piece is restored when a GPU of its model frees up.
- Parked pieces get free GPUs before running pieces that must move.
- A piece with no GPU process of its session yet still holds its share on the GPU it was given,
  within the room the running pieces leave (user decision), so no one else is placed there. With
  the shared pool on (`idle_holds_share=False`, SPEC 2.16.4) it holds nothing: the GPU goes to the
  spot session that starts using it first, and a late starter is handled as above (moved, errored,
  or parked). An idle piece whose GPU has no room is given another GPU with room, if any, so
  it does not have to be moved once it starts. Nothing here ever stops or removes a session.
- Such a piece whose GPU can no longer host spots, or whose limit an out-of-memory error dropped
  to 1 MiB, is given another GPU with room (`Rehome`, no checkpoint since nothing runs) after the
  running and parked pieces are served; until then it holds no share anywhere.
- Consolidation only when a piece must move and its share fits nowhere (user decision): smaller
  pieces on one GPU are moved elsewhere so that GPU has room; the waiting piece moves next tick.
  Spread-out spots are otherwise left alone, since every move pauses a program for seconds.
- One action per session per tick: if several of its GPUs are reclaimed at once, the next one is
  handled on the next tick.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from .model import GpuState, GpuVerdict


@dataclass(frozen=True)
class RunningSpot:
    container_id: str
    gpus: frozenset[str]  # GPUs its processes are on right now
    allowed: tuple[str, ...]  # GPUs attached to the container
    since: float  # when the monitor first saw it on its current GPU
    oom_ready: bool = True  # at least one process has the out-of-memory signal handler installed
    assigned: str | None = None  # the GPU this session was given (None: not known); one-piece form
    share: float = 1.0  # its share of one GPU; for the one-piece form
    short: bool = False  # its memory limit is below its share (placed on a fragmented GPU); one-piece form
    pieces: tuple[tuple[str, float], ...] = ()  # (GPU, share) it was given, one per piece; wins over `assigned`
    short_gpus: frozenset[str] = frozenset()  # GPUs where its limit is below the piece's share
    ready_gpus: frozenset[str] | None = None  # GPUs where a process has the handler (None: `oom_ready` for all)

    def received(self) -> dict[str, float] | None:
        """GPU -> share of the pieces it was given; None when that is not known."""
        if self.pieces:
            return dict(self.pieces)
        return {self.assigned: self.share} if self.assigned else None

    def piece(self, gpu: str) -> float:
        rec = self.received()
        return rec.get(gpu, self.share) if rec else self.share

    def ready_on(self, gpu: str) -> bool:
        return self.oom_ready if self.ready_gpus is None else gpu in self.ready_gpus

    def short_on(self, gpu: str) -> bool:
        return gpu in self.short_gpus or (self.short and len(self.gpus) == 1)


@dataclass(frozen=True)
class ParkedSpot:
    container_id: str
    src: str  # GPU of the reclaimed piece, the one it was checkpointed off
    allowed: tuple[str, ...]
    since: float  # when it was parked
    share: float = 1.0  # the share of that piece
    others: tuple[str, ...] = ()  # GPUs of the session's other pieces: never a target (device-map swap)
    span: tuple[str, ...] = ()  # other GPUs the parked processes also used: must host spots again to restore


@dataclass(frozen=True)
class IdleSpot:
    """A piece of a spot session with no GPU process of the session on its GPU (SPEC 2.12 rules 1-1, 1-2)."""

    container_id: str
    assigned: str  # the GPU its piece was given
    allowed: tuple[str, ...]
    share: float = 1.0  # the share of that piece
    limited: bool = False  # an out-of-memory error dropped its memory limit to 1 MiB
    others: tuple[str, ...] = ()  # GPUs of the session's other pieces: never a target


@dataclass(frozen=True)
class Move:
    container_id: str
    src: str
    dst: str
    reason: str


@dataclass(frozen=True)
class Park:
    container_id: str
    src: str
    reason: str


@dataclass(frozen=True)
class Restore:
    container_id: str
    src: str
    dst: str


@dataclass(frozen=True)
class Oom:
    container_id: str
    gpu: str
    reason: str


@dataclass(frozen=True)
class Hold:
    """Processes on GPUs the session was not given: off those GPUs at once, not restored."""

    container_id: str
    gpus: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Resize:
    """Raise a session's memory limit to its full share once its GPU has room (SPEC 2.12 rule 3-1)."""

    container_id: str
    gpu: str


@dataclass(frozen=True)
class Rehome:
    """Give a spot session with no GPU process a GPU it may use (SPEC 2.12 rule 1-2)."""

    container_id: str
    src: str
    dst: str


Action = Move | Park | Restore | Oom | Hold | Resize | Rehome


def can_host(v: GpuVerdict | None) -> bool:
    """Whether spot sessions may be (or stay) on this GPU."""
    return v is not None and (v.state is GpuState.LENDABLE or (v.state is GpuState.LENT and not v.must_reclaim))


def idle_stays(spot: IdleSpot, verdicts: Mapping[str, GpuVerdict]) -> bool:
    """A spot session with no GPU process keeps the GPU it was given (else it is rehomed, rule 1-2)."""
    return not spot.limited and can_host(verdicts.get(spot.assigned))


def plan(
    verdicts: Mapping[str, GpuVerdict],
    running: Sequence[RunningSpot],
    parked: Sequence[ParkedSpot],
    *,
    now: float,
    can_checkpoint: bool,
    oom_grace: float,
    oomed: Mapping[tuple[str, str], float] | None = None,
    busy: frozenset[str] = frozenset(),
    idle: Mapping[str, float] | None = None,
    idle_spots: Sequence[IdleSpot] = (),
    idle_holds_share: bool = True,
) -> list[Action]:
    """
    `oomed`: when each (container, GPU) piece last got the out-of-memory error; `busy`: containers
    with an operation in flight, left alone this tick; `idle`: share held on each GPU by pieces
    with no GPU process yet; `idle_spots`: those pieces themselves, which also get rehomed.
    `idle_holds_share=False` (shared pool, SPEC 2.16.4): idle pieces hold no share at all.
    """
    oomed = oomed or {}
    actions: list[Action] = []
    eps = 1e-6

    # Share already on each GPU, oldest sessions first; a piece that would push a GPU over a
    # total of 1 is "over" and must leave (e.g. two sessions placed at the same time).
    used: dict[str, float] = {}
    over: set[tuple[str, str]] = set()
    for s in sorted(running, key=lambda s: s.since):
        rec = s.received()
        for g in sorted(s.gpus):
            if rec is not None and g not in rec:
                continue  # a GPU it was not given: held below, holds no share
            if used.get(g, 0.0) + s.piece(g) > 1 + eps:
                over.add((s.container_id, g))
            else:
                used[g] = used.get(g, 0.0) + s.piece(g)
    # Idle pieces come after running ones: they never push a running piece off its GPU.
    idle_shares = dict(idle or {}) if idle_holds_share else {}
    for i in idle_spots if idle_holds_share else ():
        if idle_stays(i, verdicts):
            idle_shares[i.assigned] = idle_shares.get(i.assigned, 0.0) + i.share
    for g, share in idle_shares.items():
        used[g] = used.get(g, 0.0) + max(min(share, 1.0 - used.get(g, 0.0)), 0.0)

    def room(u: str) -> float:
        return 1.0 - used.get(u, 0.0)

    def target(
        src: str,
        allowed: Sequence[str],
        share: float,
        *,
        may_return: bool = False,
        hold: bool = True,
        exclude: Collection[str] = (),
    ) -> str | None:
        """The fullest GPU of src's model with room for `share`; a parked piece may go back to src."""
        model = verdicts[src].model if src in verdicts else None
        candidates = [
            verdicts[u]
            for u in allowed
            if u in verdicts
            and (u != src or may_return)
            and u not in exclude
            and (verdicts[u].state is GpuState.LENDABLE
                 or (verdicts[u].state is GpuState.LENT and not verdicts[u].must_reclaim))
            and (model is None or verdicts[u].model == model)
            and room(u) + eps >= share
        ]
        if not candidates:
            return None
        best = min(candidates, key=lambda v: (room(v.uuid) - share, -(v.spot_capacity or v.lendable_memory)))
        if hold:
            used[best.uuid] = used.get(best.uuid, 0.0) + share  # promised this tick
        return best.uuid

    def hosts(u: str) -> bool:
        return can_host(verdicts.get(u))

    on_gpu: dict[str, list[tuple[RunningSpot, float]]] = {}  # GPU -> (session, its piece there)
    for r in running:
        rec = r.received()
        for g in r.gpus:
            if (r.container_id, g) not in over and (rec is None or g in rec):
                on_gpu.setdefault(g, []).append((r, r.piece(g)))
    moving: set[str] = set()  # sessions given a move this tick to make room for another

    def make_room(s: RunningSpot, src: str, share: float) -> list[Move]:
        """Moves that free one GPU enough for `s`'s piece (fewest moves wins), or [] if none can."""
        model = verdicts[src].model if src in verdicts else None
        own = set(s.received() or ()) - {src}
        best: tuple[str, list[Move], dict[str, float]] | None = None
        for u in s.allowed:
            # src itself counts when it may still host spots: a piece that arrived over the top
            # of a fragmented GPU can stay once the smaller ones leave it.
            if u in own or not hosts(u) or (model is not None and verdicts[u].model != model):
                continue
            sim = dict(used)
            moves: list[Move] = []
            for h, hshare in sorted(on_gpu.get(u, []), key=lambda t: t[1]):
                if 1.0 - sim.get(u, 0.0) + eps >= share:
                    break
                if h.container_id in busy or h.container_id in moving or h.container_id == s.container_id:
                    continue
                hown = set(h.received() or ()) - {u}
                dests = [
                    w for w in h.allowed
                    if w not in (u, src) and w not in hown and hosts(w) and verdicts[w].model == verdicts[u].model
                    and 1.0 - sim.get(w, 0.0) + eps >= hshare
                ]
                if not dests:
                    continue
                w = min(dests, key=lambda w: (1.0 - sim.get(w, 0.0) - hshare,
                                              -(verdicts[w].spot_capacity or verdicts[w].lendable_memory)))
                sim[w] = sim.get(w, 0.0) + hshare
                sim[u] = sim.get(u, 0.0) - hshare
                moves.append(Move(h.container_id, u, w, f"making room for {s.container_id[:12]}"))
            if moves and 1.0 - sim.get(u, 0.0) + eps >= share and (best is None or len(moves) < len(best[1])):
                best = (u, moves, sim)
        if best is None:
            return []
        u, moves, sim = best
        used.clear()
        used.update(sim)
        used[u] = used.get(u, 0.0) + share  # held for the waiting piece
        moving.update(m.container_id for m in moves)
        return moves

    running_on = {(r.container_id, g) for r in running for g in r.gpus}
    acted: set[str] = set()  # one action per session per tick: its operations run one at a time
    for p in sorted(parked, key=lambda p: p.since):
        if p.container_id in busy or p.container_id in acted or (p.container_id, p.src) in running_on:
            continue  # partly parked: restore once all its processes are off the GPU
        if not all(hosts(g) for g in p.span):
            continue  # its processes also used these GPUs: they come back only where they were
        dst = target(p.src, p.allowed, p.share, may_return=True, exclude=p.others)
        if dst is not None:
            actions.append(Restore(p.container_id, p.src, dst))
            acted.add(p.container_id)

    for s in sorted(running, key=lambda s: s.since):
        if s.container_id in busy or s.container_id in moving or s.container_id in acted:
            continue
        # The spot side is not trusted (SPEC 2.12): a process on any GPU but the ones the session
        # was given, e.g. after changing CUDA_VISIBLE_DEVICES, leaves that GPU right away.
        rec = s.received()
        off = tuple(sorted(s.gpus - set(rec))) if rec is not None else ()
        if off:
            actions.append(Hold(s.container_id, off, f"on GPU(s) it was not given: {', '.join(off)}"))
            continue
        todo: tuple[str, str] | None = None
        resize: Resize | None = None
        for src in sorted(s.gpus):
            v = verdicts.get(src)
            if (s.container_id, src) in over:
                reason = "spot sessions on this GPU exceed one GPU in total"
            elif v is None:
                reason = "GPU not observed"
            elif v.state is GpuState.LENT and not v.must_reclaim:
                if resize is None and s.short_on(src):
                    resize = Resize(s.container_id, src)
                continue
            else:
                reason = "; ".join(v.reasons) or f"GPU is {v.state}"
            todo = (src, reason)
            break  # the next reclaimed GPU of this session waits for the next tick
        if todo is None:
            if resize is not None:
                actions.append(resize)
            continue
        src, reason = todo
        share = s.piece(src)
        dst = target(src, s.allowed, share, exclude=set(rec or ()) - {src})
        last = oomed.get((s.container_id, src))
        if dst is not None:
            actions.append(Move(s.container_id, src, dst, reason))
            continue
        room_moves = make_room(s, src, share) if can_checkpoint else []
        if room_moves:
            actions.extend(room_moves)  # it moves next tick, into the room these make
            acted.update(m.container_id for m in room_moves)
        elif can_checkpoint and not s.ready_on(src):
            actions.append(Park(s.container_id, src, reason))  # no process could see the error
        elif last is None:
            actions.append(Oom(s.container_id, src, reason))
        elif can_checkpoint and now - last >= oom_grace:
            actions.append(Park(s.container_id, src, reason))  # still holding the GPU
        elif not can_checkpoint and now - last >= oom_grace:
            actions.append(Oom(s.container_id, src, reason))

    # Pieces with no GPU process come last: they wait for room without holding the owner's GPU.
    for i in sorted(idle_spots, key=lambda i: (i.container_id, i.assigned)):
        if i.container_id in busy or i.container_id in acted or i.container_id in {a.container_id for a in actions}:
            continue
        if idle_stays(i, verdicts) and (idle_holds_share or room(i.assigned) + eps >= i.share):
            continue
        # Pool mode, GPU without room: a better GPU if there is one; else it stays (it has to
        # wait where it is, and is handled when it starts: moved, errored, or parked).
        dst = target(i.assigned, i.allowed, i.share, may_return=i.limited, hold=idle_holds_share, exclude=i.others)
        if dst is not None:
            actions.append(Rehome(i.container_id, i.assigned, dst))
    return actions
