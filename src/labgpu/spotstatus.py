"""
Per-session GPU lending figures from the spot controller's status file (SPEC 1.13, 2.9.1).

Pure module: no Backend.AI, NVML, or Docker imports.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .sizes import MiB

BLOCKED_LIMIT = "1m"  # HAMi-core limit for GPUs the session must not use (0 would mean unlimited)
STATUS_FILE = "status.json"  # inside the monitor state dir (SPEC 2.9.1)
DEFAULT_MAX_AGE = 60.0


# Monitor states in which a GPU can host a spot session (SPEC 2.4, 2.12).
SPOT_STATES = frozenset({"LENDABLE", "LENT"})


@dataclass(frozen=True)
class GpuLending:
    lent: bool
    since: float | None
    state: str = ""
    lendable_memory: int = 0  # bytes a spot session may use on this GPU right now
    spot_share: float = 0.0  # total share of the spot sessions on it (0..1)
    spot_capacity: int = 0  # bytes all spot sessions on it may use together (SPEC 2.9.1)
    spots: tuple[tuple[float, float], ...] = ()  # (share, first seen) of each spot session on it


@dataclass(frozen=True)
class SessionLending:
    lent: int  # how many of the session's GPUs are lent right now
    total: int  # how many GPUs of this plugin the session holds
    since: float  # earliest lend start (unix seconds), 0 when nothing is lent
    lendable: int = 0  # how many of them could take a spot session right now (LENDABLE or LENT)


# Spot session states and the numbers they are reported as (SPEC 2.14).
# Powers of two: the mean of two different codes (duplicate series after a restart) is never a code.
SPOT_SESSION_CODES = {"running": 1, "idle": 2, "parked": 4, "held": 8, "oom": 16}


@dataclass(frozen=True)
class SpotSessionState:
    state: str
    since: float  # unix seconds it entered the state, 0 when unknown


def parse_status(text: str, now: float, max_age: float = DEFAULT_MAX_AGE) -> dict[str, GpuLending] | None:
    """GPU UUID -> lending state, or None when the file is stale or malformed (report nothing)."""
    try:
        data = json.loads(text)
        updated = float(data["updated_at"])
        gpus = data["gpus"]
    except (ValueError, KeyError, TypeError):
        return None
    if now - updated > max_age:
        return None
    # With spot turned off in the monitor, no GPU offers room for spot sessions.
    spot_on = data.get("spot_enabled", True) is not False
    result: dict[str, GpuLending] = {}
    for g in gpus:
        uuid = g.get("uuid")
        if not uuid:
            continue
        since = g.get("lent_since")
        result[uuid] = GpuLending(
            lent=g.get("lent_job") is not None,
            since=float(since) if since else None,
            state=str(g.get("state", "")) if spot_on else "",
            lendable_memory=int(g.get("lendable_memory") or 0),
            spot_share=float(g.get("spot_share") or (1.0 if g.get("lent_job") else 0.0)),
            spot_capacity=int(g.get("spot_capacity") or g.get("lendable_memory") or 0),
            spots=tuple(
                (float(sp.get("share") or 1.0), float(sp.get("seen") or 0.0))
                for sp in g.get("spots") or () if isinstance(sp, dict)
            ),
        )
    return result


def read_status(path: Path, now: float, max_age: float = DEFAULT_MAX_AGE) -> dict[str, GpuLending] | None:
    try:
        return parse_status(path.read_text(), now, max_age)
    except OSError:
        return None


def parse_spot_sessions(
    text: str, now: float, max_age: float = DEFAULT_MAX_AGE
) -> dict[str, SpotSessionState] | None:
    """Container ID prefix (12) -> spot session state, or None when the file is stale or malformed."""
    try:
        data = json.loads(text)
        updated = float(data["updated_at"])
        sessions = data.get("spot_sessions") or {}
    except (ValueError, KeyError, TypeError):
        return None
    if now - updated > max_age or not isinstance(sessions, dict):
        return None
    result: dict[str, SpotSessionState] = {}
    for cid, entry in sessions.items():
        if not isinstance(entry, dict) or entry.get("state") not in SPOT_SESSION_CODES:
            continue
        result[str(cid)[:12]] = SpotSessionState(str(entry["state"]), float(entry.get("since") or 0.0))
    return result


def read_spot_sessions(
    path: Path, now: float, max_age: float = DEFAULT_MAX_AGE
) -> dict[str, SpotSessionState] | None:
    try:
        return parse_spot_sessions(path.read_text(), now, max_age)
    except OSError:
        return None


def session_lending(
    uuids_by_container: Mapping[str, Iterable[str]],
    own_uuids: Collection[str],
    status: Mapping[str, GpuLending],
) -> dict[str, SessionLending]:
    """
    Figures for every container holding at least one of this plugin's GPUs. A GPU missing from the
    status file counts as not lent: the controller reports every GPU it can see.
    """
    result: dict[str, SessionLending] = {}
    for cid, uuids in uuids_by_container.items():
        mine = [u for u in uuids if u in own_uuids]
        if not mine:
            continue
        lent = [status[u] for u in mine if u in status and status[u].lent]
        starts = [g.since for g in lent if g.since]
        lendable = sum(1 for u in mine if u in status and status[u].state in SPOT_STATES)
        result[cid] = SessionLending(
            lent=len(lent), total=len(mine), since=min(starts) if starts else 0.0, lendable=lendable
        )
    return result


def spot_session_states(
    uuids_by_container: Mapping[str, Iterable[str]],
    own_uuids: Collection[str],
    states: Mapping[str, SpotSessionState],
) -> dict[str, SpotSessionState]:
    """
    States of the spot sessions of this plugin's GPU model (their LABGPU_SPOT_UUIDS name one of
    its GPUs) that the monitor lists; sessions it does not know yet are left out (SPEC 2.14).
    """
    result: dict[str, SpotSessionState] = {}
    for cid, uuids in uuids_by_container.items():
        if not any(u in own_uuids for u in uuids):
            continue
        state = states.get(cid[:12])
        if state is not None:
            result[cid] = state
    return result


def unreported(
    handed: Iterable[tuple[str, float, float]], status: Mapping[str, GpuLending] | None
) -> dict[str, float]:
    """
    Shares this plugin handed out (uuid, time, share) that the status file does not list yet, per
    GPU. A listed spot on the same GPU with the same share, first seen after the hand-out, accounts
    for it (one to one), so no share is counted twice (SPEC 2.12).
    """
    listed = {u: list(g.spots) for u, g in (status or {}).items()}
    taken: dict[str, float] = {}
    for uuid, t, share in sorted(handed, key=lambda h: h[1]):
        match = next(
            (i for i, (sh, seen) in enumerate(listed.get(uuid, [])) if abs(sh - share) < 1e-6 and seen >= t),
            None,
        )
        if match is not None:
            del listed[uuid][match]
        else:
            taken[uuid] = taken.get(uuid, 0.0) + share
    return taken


def spot_capacity(own_uuids: Collection[str], status: Mapping[str, GpuLending] | None) -> int:
    """
    How many spot sessions this GPU model can hold right now: one per GPU that is lendable or
    already lent (SPEC 2.12). Unknown status means none (fail safe).
    """
    if status is None:
        return 0
    return sum(1 for u in own_uuids if u in status and status[u].state in SPOT_STATES)


def pool_slots(own_uuids: Collection[str], status: Mapping[str, GpuLending] | None, slots: int) -> int:
    """
    Spot slot capacity with the shared pool on (SPEC 2.16.5): `slots` while the monitor is alive
    and reports at least one GPU of this model with spot turned on, whatever state the GPUs are in
    (a session may be created while every GPU is the owners'; it only waits when it uses the GPU).
    A stale or missing status file, spot off, or no GPU of this model here means none (fail safe).
    """
    if status is None:
        return 0
    return slots if any(u in status and status[u].state for u in own_uuids) else 0


def pick_idle_gpu(
    own_uuids: Iterable[str],
    status: Mapping[str, GpuLending] | None,
    share: float = 1.0,
    taken: Mapping[str, float] | None = None,
) -> tuple[str, int, float] | None:
    """
    Pool mode (SPEC 2.16.4): the GPU a new spot session starts out on. No share is reserved there,
    so it is only a starting point: the GPU that can host spots with the most room (running spot
    shares only), ties to the larger spot capacity, so late starters meet as few others as
    possible. Returns (uuid, spot capacity in bytes, share of that capacity to cap it at) or None
    when no GPU can host spots now; the cap is the session's share, or the room left if less.
    """
    if status is None:
        return None
    rooms = _rooms(own_uuids, status, taken or {})
    if not rooms:
        return None
    u, left, capacity = max(rooms, key=lambda r: (r[1], r[2]))
    return u, capacity, min(share, max(left, 0.0))


def _rooms(
    own_uuids: Iterable[str], status: Mapping[str, GpuLending], taken: Mapping[str, float]
) -> list[tuple[str, float, int]]:
    """(uuid, share left, spot capacity) for every GPU that can host spot sessions now."""
    return [
        (u, 1.0 - status[u].spot_share - taken.get(u, 0.0), status[u].spot_capacity)
        for u in own_uuids
        if u in status and status[u].state in SPOT_STATES
    ]


def pick_spot_gpu(
    own_uuids: Iterable[str],
    status: Mapping[str, GpuLending] | None,
    share: float = 1.0,
    taken: Mapping[str, float] | None = None,
) -> tuple[str, int] | None:
    """
    The GPU a new spot session with `share` gets (SPEC 2.12): LENDABLE or LENT with room for the
    share (after `taken`, shares this plugin just handed out), the one left fullest, ties to the
    larger spot capacity. Returns (uuid, spot capacity in bytes) or None when nothing fits.
    """
    if status is None:
        return None
    fits = [r for r in _rooms(own_uuids, status, taken or {}) if r[1] + 1e-6 >= share]
    if not fits:
        return None
    u, _left, capacity = min(fits, key=lambda r: (r[1] - share, -r[2]))
    return u, capacity


def roomiest_spot_gpu(
    own_uuids: Iterable[str], status: Mapping[str, GpuLending] | None, taken: Mapping[str, float] | None = None
) -> tuple[str, int, float] | None:
    """When no GPU fits the share (fragmented): the GPU with the most share left, its capacity and room."""
    if status is None:
        return None
    rooms = [r for r in _rooms(own_uuids, status, taken or {}) if r[1] > 1e-6]
    if not rooms:
        return None
    u, left, capacity = max(rooms, key=lambda r: (r[1], r[2]))
    return u, capacity, left


def split_pieces(share: Decimal, unit: Decimal) -> list[Decimal]:
    """
    A spot request cut into pieces of `unit` plus one smaller remainder piece (SPEC 2.12): 1.5 with
    unit 1.0 is 1.0 + 0.5, with unit 0.5 it is 0.5 x 3. An invalid unit means 1.0. Decimal throughout:
    the amounts are Backend.AI slot amounts.
    """
    if share <= 0:
        return []
    if not 0 < unit <= 1:
        unit = Decimal(1)
    whole, rest = divmod(share, unit)
    pieces = [unit] * int(whole)
    if rest > 0:
        pieces.append(rest)
    return pieces


@dataclass(frozen=True)
class PiecePlacement:
    uuid: str  # "" when no GPU can host the piece at all
    share: Decimal  # what it got: below `requested` on a fragmented GPU
    requested: Decimal
    cap: int  # memory limit in bytes: its share of that GPU's spot capacity (0: hard cap, nothing can host it)


def pick_spot_pieces(
    own_uuids: Iterable[str],
    status: Mapping[str, GpuLending] | None,
    pieces: Iterable[Decimal],
    taken: Mapping[str, float] | None = None,
) -> list[PiecePlacement]:
    """
    The GPU of each piece of a new spot session (SPEC 2.12), largest piece first. A piece goes to
    the GPU that is LENDABLE or LENT with room for it (after `taken`, shares this plugin just
    handed out, and the pieces already placed in this call) and is left fullest, ties to the larger
    spot capacity. A piece no GPU has room for (fragmented) goes to the GPU with the most room and
    gets only that room; with no hosting GPU at all it gets uuid "". Results come in the order
    pieces were placed (largest first); pieces on the same GPU are not merged here.
    """
    ordered = sorted(pieces, reverse=True)
    if status is None:
        return [PiecePlacement("", Decimal(0), p, 0) for p in ordered]
    rooms = {u: (left, cap) for u, left, cap in _rooms(own_uuids, status, taken or {})}
    given: dict[str, float] = {}

    def left(u: str) -> float:
        return rooms[u][0] - given.get(u, 0.0)

    out: list[PiecePlacement] = []
    for p in ordered:
        want = float(p)
        fits = [u for u in rooms if left(u) + 1e-6 >= want]
        if fits:
            u = min(fits, key=lambda u: (left(u) - want, -rooms[u][1]))
            give = p
        else:
            roomy = [u for u in rooms if left(u) > 1e-6]
            u = max(roomy, key=lambda u: (left(u), rooms[u][1])) if roomy else ""
            give = Decimal(int(left(u) * 100 + 1e-6)) / 100 if u else Decimal(0)
            if give <= 0:
                u, give = "", Decimal(0)
        if u:
            given[u] = given.get(u, 0.0) + float(give)
        out.append(PiecePlacement(u, give, p, int(rooms[u][1] * float(give)) if u else 0))
    return out


def merge_placements(placed: Iterable[PiecePlacement]) -> list[PiecePlacement]:
    """
    Pieces on the same GPU become one (their shares and limits add up, the share at most 1); largest
    share first, ties in placing order.
    """
    merged: dict[str, PiecePlacement] = {}
    for p in placed:
        old = merged.get(p.uuid)
        merged[p.uuid] = p if old is None else PiecePlacement(
            p.uuid, min(old.share + p.share, Decimal(1)), old.requested + p.requested, old.cap + p.cap
        )
    return sorted(merged.values(), key=lambda p: -p.share)


def piece_env(
    placed: Sequence[PiecePlacement], all_uuids: Sequence[str], unit: Decimal, total: Decimal
) -> dict[str, str]:
    """
    The env a new spot container gets for its pieces (SPEC 2.12): the GPUs holding pieces are the
    only ones CUDA sees (largest share first, cuda:0, cuda:1, ...), each limited to its share of
    its spot capacity; every other attached GPU follows at 1 MiB. `placed` is merged and sorted.
    """
    held = [p.uuid for p in placed]
    order = held + [u for u in all_uuids if u not in held]
    mib = [max(p.cap // MiB, 1) for p in placed]
    env = {
        "LABGPU_SPOT_PIECES": ",".join(f"{p.uuid}:{format_share(p.share)}" for p in placed),
        "LABGPU_SPOT_UNIT": format_share(unit),
        "LABGPU_SPOT_SHARE": format_share(total),
        # Below share x capacity on a fragmented GPU; the monitor raises it once there is room.
        "LABGPU_SPOT_CAP": str(mib[0] if mib else 1),
        "LABGPU_SPOT_CAPS": ",".join(str(m) for m in mib),
        "CUDA_VISIBLE_DEVICES": ",".join(held),
    }
    for i in range(len(order)):
        env[f"CUDA_DEVICE_MEMORY_LIMIT_{i}"] = f"{mib[i]}m" if i < len(mib) else BLOCKED_LIMIT
    return env


def format_share(share: Decimal) -> str:
    """A share as plain decimal text ("0.5", "1", "10"), the form the env variables carry."""
    return format(share.normalize(), "f")


def uuids_from_env(env: Iterable[str], name: str = "LABGPU_DEVICE_UUIDS") -> list[str]:
    """The GPUs a session holds (or, with LABGPU_SPOT_UUIDS, a spot session may use), from its env."""
    for item in env:
        key, _, value = item.partition("=")
        if key == name:
            return [u for u in value.split(",") if u]
    return []
