"""
Carry out spot placement actions (SPEC 2.12): NVIDIA cuda-checkpoint for moving and parking,
signals for eviction. Thin adapter; the decisions live in `labgpu.spot.placement`.

Everything goes through `docker exec` into the spot container, the way the agent itself works
through the Docker daemon: the agent (and so the monitor) may run as an ordinary user in the docker
group, which cannot touch other users' processes on the host (SPEC 2.13). The spot plugin mounts
cuda-checkpoint into every spot container read-only at `CONTAINER_CUDA_CHECKPOINT`.

Commands run as the **owner of the target process** (its uid:gid), not root. Backend.AI also writes
the HAMi-core hook into the container's /etc/ld.so.preload, so it loads into every process there,
including cuda-checkpoint, and it must be able to open the session's shared cache file, which
belongs to the session user (as root it fails with EACCES). The owner may checkpoint and signal
its own processes.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger("ai.backend.labgpu.spot.ckpt")

MIN_DRIVER_FOR_MOVE = 580
CONTAINER_CUDA_CHECKPOINT = "/opt/labgpu/cuda-checkpoint"
EVICT_MARKER = "/tmp/labgpu-spot-evicted"
# The container env carries HAMi-core (LD_PRELOAD) and a CUDA_VISIBLE_DEVICES meant for
# the user's program; cuda-checkpoint itself must run without them.
CLEAN_ENV = ("env", "-u", "LD_PRELOAD", "-u", "CUDA_VISIBLE_DEVICES")


class CheckpointError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProcIdentity:
    pid: int  # inside the container (last NSpid entry)
    user: str  # "uid:gid" for `docker exec -u` (numeric ids are the same inside the container)


def device_map(src: str, dst: str, visible: Sequence[str]) -> str:
    """cuda-checkpoint wants a bijection over every GPU the process can see: swap src and dst."""
    pairs = []
    for u in dict.fromkeys([*visible, src, dst]):
        new = dst if u == src else src if u == dst else u
        pairs.append(f"{u}={new}")
    return ",".join(pairs)


def driver_major(version: str) -> int:
    try:
        return int(version.split(".")[0])
    except ValueError:
        return 0


def identify(host_pid: int, proc_root: Path = Path("/proc")) -> ProcIdentity:
    """Container PID and owner of a host process, from /proc/<pid>/status (world-readable)."""
    fields: dict[str, list[str]] = {}
    try:
        for line in (proc_root / str(host_pid) / "status").read_text().splitlines():
            key, _, value = line.partition(":")
            fields[key] = value.split()
        return ProcIdentity(int(fields["NSpid"][-1]), f"{fields['Uid'][0]}:{fields['Gid'][0]}")
    except (OSError, ValueError, KeyError, IndexError) as e:
        raise CheckpointError(f"cannot identify host pid {host_pid}: {e}") from e


def has_handler(host_pid: int, signum: int, proc_root: Path = Path("/proc")) -> bool:
    """Whether the process catches `signum` (SigCgt bit signum-1 in /proc/<pid>/status)."""
    try:
        for line in (proc_root / str(host_pid) / "status").read_text().splitlines():
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) >> (signum - 1) & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


def device_minor(pci_bus_id: str, proc_root: Path = Path("/proc")) -> int | None:
    """/dev/nvidia<minor> of a GPU, from the driver's world-readable /proc information file."""
    domain, _, rest = pci_bus_id.partition(":")
    bus = f"{domain[-4:]}:{rest}".lower()
    try:
        for line in (proc_root / "driver" / "nvidia" / "gpus" / bus / "information").read_text().splitlines():
            if line.startswith("Device Minor:"):
                return int(line.split(":", 1)[1])
    except (OSError, ValueError):
        pass
    return None


class DockerExec:
    """Runs a command inside a container through the Docker daemon."""

    def __init__(self, docker: str = "docker", timeout: float = 60.0) -> None:
        self.docker = docker
        self.timeout = timeout

    def __call__(self, container_id: str, *argv: str, user: str) -> str:
        cmd = [self.docker, "exec", "-u", user, container_id, *argv]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise CheckpointError(f"{' '.join(argv[:4])}: {e}") from e
        if proc.returncode != 0:
            # Both streams: HAMi-core writes its banner to stderr, cuda-checkpoint its error to stdout.
            out = " | ".join(x.strip() for x in (proc.stdout, proc.stderr) if x.strip())
            raise CheckpointError(f"{' '.join(argv[:6])} failed (rc={proc.returncode}): {out}")
        return proc.stdout


class CudaCheckpoint:
    def __init__(
        self,
        host_path: Path,
        timeout: float = 60.0,
        *,
        run: Callable[..., str] | None = None,
        identify: Callable[[int], ProcIdentity] = identify,
    ) -> None:
        self.host_path = host_path  # what the spot plugin mounts; checked here, run in the container
        self.run = run or DockerExec(timeout=timeout)
        self.identify = identify

    def available(self, driver_version: str) -> str | None:
        """None when usable, otherwise why not."""
        if not os.access(self.host_path, os.X_OK):
            return f"{self.host_path} not found or not executable"
        if driver_major(driver_version) < MIN_DRIVER_FOR_MOVE:
            return f"driver {driver_version} < {MIN_DRIVER_FOR_MOVE}"
        return None

    def _each(self, cid: str, action: str, pids: Sequence[int], *extra: str) -> None:
        for pid in pids:
            who = self.identify(pid)
            self.run(
                cid, *CLEAN_ENV, CONTAINER_CUDA_CHECKPOINT,
                "--action", action, "--pid", str(who.pid), *extra,
                user=who.user,
            )

    def park(self, cid: str, pids: Sequence[int]) -> None:
        """Lock and checkpoint: the processes stop issuing GPU work and free the GPU."""
        self._each(cid, "lock", pids)
        try:
            self._each(cid, "checkpoint", pids)
        except CheckpointError:
            self._try(lambda: self._each(cid, "unlock", pids))
            raise

    def restore(self, cid: str, pids: Sequence[int], src: str, dst: str, visible: Sequence[str]) -> None:
        extra = () if src == dst else ("--device-map", device_map(src, dst, visible))
        self._each(cid, "restore", pids, *extra)
        self._each(cid, "unlock", pids)

    def move(self, cid: str, pids: Sequence[int], src: str, dst: str, visible: Sequence[str]) -> None:
        self.park(cid, pids)
        try:
            self.restore(cid, pids, src, dst, visible)
        except CheckpointError:
            # Put it back where it was rather than leave it frozen.
            self._try(lambda: self.restore(cid, pids, src, src, visible))
            raise

    def gate(self, cid: str, allow: Sequence[int], deny: Sequence[int]) -> None:
        """
        Device-file permissions inside the container (SPEC 2.12 rule 10): only the GPUs the session
        was given can be opened; the others stay attached for moving but mode 000. As root (the
        files belong to root); a spot user with sudo can undo it, which rule 10's hold still catches.
        """
        cmds = [f"chmod 666 /dev/nvidia{m}" for m in allow] + [f"chmod 000 /dev/nvidia{m}" for m in deny]
        if cmds:
            self.run(cid, "sh", "-c", "; ".join(cmds), user="root")

    def place(
        self, cid: str, pid: int, order: Sequence[str], sizes: Sequence[int], shares: Sequence[float] = ()
    ) -> None:
        place(cid, pid, order=order, sizes=sizes, run=self.run, identify=self.identify, shares=shares)

    def read_spot_env(self, cid: str, user: str) -> str | None:
        """The spot env file the monitor last wrote in the container, None if there is none."""
        try:
            return self.run(cid, "cat", SPOT_ENV_FILE, user=user)
        except CheckpointError:
            return None

    def place_as(
        self, cid: str, user: str, order: Sequence[str], sizes: Sequence[int], shares: Sequence[float] = ()
    ) -> None:
        """Like place() for a session with no process to read the user from (SPEC 2.12 rule 1-2)."""
        place(cid, 0, order=order, sizes=sizes, run=self.run, user=user, shares=shares)

    def raise_oom(
        self,
        cid: str,
        pids: Sequence[int],
        order: Sequence[str],
        reason: str,
        limits: Sequence[int] | None = None,
        shares: Sequence[float] = (),
    ) -> None:
        raise_oom(
            cid, pids, order=order, reason=reason, run=self.run, identify=self.identify,
            limits=limits, visible=len(shares) or 1, shares=shares,
        )

    def notify_resume(self, cid: str, user: str) -> None:
        notify_resume(cid, user, run=self.run)

    @staticmethod
    def _try(fn: Callable[[], None]) -> None:
        try:
            fn()
        except CheckpointError as e:
            log.error("rollback failed: %s", e)


# Real-time signal the spot sitecustomize turns into torch.OutOfMemoryError (SPEC 2.12). Not
# SIGUSR1/2: HAMi-core takes SIGUSR1 when CUDA initialises and replaces Python's handler.
OOM_SIGNAL = 44  # SIGRTMIN + 10 with glibc; passed to the container as LABGPU_SPOT_OOM_SIGNAL
BLOCKED_BYTES = 1 << 20
# SPEC 2.15: sent when a reclaimed session can use a GPU again, only to processes that catch it.
RESUME_SIGNAL = 45  # SIGRTMIN + 11; passed to the container as LABGPU_SPOT_RESUME_SIGNAL
STATE_FILE_NAME = "labgpu-spot-state"  # in the kernel config dir, /home/config inside
CONTAINER_STATE_FILE = f"/home/config/{STATE_FILE_NAME}"

SPOT_ENV_FILE = "/tmp/labgpu-spot-env"  # read by the injected sitecustomize in new programs

# Runs inside the container as the session user. HAMi-core is loaded into every process there
# through /etc/ld.so.preload, so its runtime limit setter is reachable with ctypes.CDLL(None); the
# limit lives in the session's shared region and every later allocation re-reads it. It also
# rewrites SPOT_ENV_FILE so programs started later see the GPU order and limits in force.
_PY = """
import ctypes, os, sys
limits, pids, sig, env_text = eval(sys.argv[1]), eval(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
try:
    f = ctypes.CDLL(None).set_current_device_memory_limit
    f.argtypes = [ctypes.c_int, ctypes.c_size_t]
    for dev, size in limits:
        f(dev, size)
except AttributeError:
    print("HAMi-core not loaded: memory limit unchanged", file=sys.stderr)
if env_text:
    tmp = "%s.%d" % (sys.argv[5], os.getpid())
    with open(tmp, "w") as out:
        out.write(env_text)
    os.replace(tmp, sys.argv[5])
for pid in pids:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
"""
_SH = 'if [ -n "$1" ]; then printf "%s\\n" "$1" > ' + EVICT_MARKER + """; fi
shift
for py in python3 python; do
  command -v "$py" >/dev/null 2>&1 && exec "$py" -c "$@"
done
echo "no python in the container" >&2; exit 1"""


def spot_env(
    order: Sequence[str], limits: Sequence[int], visible: int = 1, shares: Sequence[float] = ()
) -> str:
    """
    What a program started now must see (SPEC 2.12): only the GPUs the session currently holds
    pieces on (`order[:visible]`, as cuda:0, cuda:1, ...), and the HAMi-core limit per index (1 MiB
    for every GPU past those). `shares`: each held GPU's share, so a restarted monitor can read the
    pieces back.
    """
    held = list(order[:visible])
    lines = [f"CUDA_VISIBLE_DEVICES={','.join(held)}", f"LABGPU_SPOT_GPU={order[0]}"]
    if shares and len(shares) == len(held):
        lines.append("LABGPU_SPOT_PIECES=" + ",".join(f"{u}:{sh:g}" for u, sh in zip(held, shares)))
    lines += [f"CUDA_DEVICE_MEMORY_LIMIT_{i}={max(b // (1 << 20), 1)}m" for i, b in enumerate(limits)]
    return "\n".join(lines) + "\n"


class SpotEnv(NamedTuple):
    gpus: tuple[str, ...]  # GPUs the session was last placed on, in CUDA index order
    limited: tuple[str, ...]  # those among them whose limit is 1 MiB
    shares: tuple[tuple[str, float], ...]  # (GPU, share) when the file carries LABGPU_SPOT_PIECES


def parse_spot_env(text: str) -> SpotEnv:
    """What spot_env() wrote: the GPUs held, which of them are at 1 MiB, and their shares (if recorded)."""
    values = dict(line.partition("=")[::2] for line in text.splitlines() if "=" in line)
    visible = values.get("CUDA_VISIBLE_DEVICES", "") or values.get("LABGPU_SPOT_GPU", "")
    gpus = tuple(u for u in visible.split(",") if u)
    limited = tuple(u for i, u in enumerate(gpus) if values.get(f"CUDA_DEVICE_MEMORY_LIMIT_{i}") == "1m")
    shares: list[tuple[str, float]] = []
    for item in values.get("LABGPU_SPOT_PIECES", "").split(","):
        uuid, _, share = item.rpartition(":")
        try:
            shares.append((uuid, float(share)))
        except ValueError:
            continue
    return SpotEnv(gpus, limited, tuple(shares))


def _hami(
    run: Callable[..., str], cid: str, user: str, limits: Sequence[int], order: Sequence[str],
    pids: Sequence[int] = (), sig: int = 0, marker: str = "", visible: int = 1, shares: Sequence[float] = (),
) -> None:
    env_text = spot_env(order, limits, visible, shares) if order else ""
    run(
        cid, "sh", "-c", _SH, "sh", marker, _PY,
        repr(list(enumerate(limits))), repr(list(pids)), str(sig), env_text, SPOT_ENV_FILE,
        user=user,
    )


def raise_oom(
    cid: str,
    pids: Sequence[int],
    *,
    order: Sequence[str],
    reason: str,
    run: Callable[..., str] | None = None,
    identify: Callable[[int], ProcIdentity] = identify,
    limits: Sequence[int] | None = None,
    visible: int = 1,
    shares: Sequence[float] = (),
) -> None:
    """
    Out-of-memory error in the spot program right now (SPEC 2.12, user decision): the HAMi-core
    limits drop to 1 MiB so any further allocation fails too, the marker file records why, and
    OOM_SIGNAL makes the injected handler raise torch.OutOfMemoryError in the main thread. Never
    kills. `order`: held GPUs (`visible` of them, index order) then the other attached ones.
    `limits`: the limit per index to apply; by default every GPU drops to 1 MiB. With pieces only
    the reclaimed piece's index drops, the others keep what they have.
    """
    run = run or DockerExec()
    who = {p: identify(p) for p in pids if _exists(p)}
    if not who:
        return
    owner = next(iter(who.values())).user
    limits = list(limits) if limits is not None else [BLOCKED_BYTES] * max(len(order), 1)
    _hami(run, cid, owner, limits, order, [w.pid for w in who.values()], OOM_SIGNAL, reason, visible, shares)


def place(
    cid: str,
    pid: int,
    *,
    order: Sequence[str],
    sizes: Sequence[int],
    run: Callable[..., str] | None = None,
    identify: Callable[[int], ProcIdentity] = identify,
    user: str = "",
    shares: Sequence[float] = (),
) -> None:
    """
    After a move or restore: the held GPUs (`order[:len(sizes)]`, cuda:0, cuda:1, ...) get `sizes`
    bytes each and every other attached GPU, including the one handed back to its owner, 1 MiB
    (SPEC 2.12). `user` ("uid:gid") instead of reading it from `pid`, for a session with no GPU
    process. `shares`: the share of each held GPU, recorded in the env file.
    """
    run = run or DockerExec()
    # Whole MiB: the env file says "<n>m", and HAMi-core compares it with the shared value.
    limits = [max(b // BLOCKED_BYTES * BLOCKED_BYTES, BLOCKED_BYTES) for b in sizes]
    limits += [BLOCKED_BYTES] * (len(order) - len(limits))
    _hami(run, cid, user or identify(pid).user, limits, order, visible=len(sizes), shares=shares)


# Runs inside the container as the session user: signal every process that catches the resume
# signal (SigCgt bit signum-1); one without a handler would die of the default action.
_RESUME_PY = """
import os, sys
sig = int(sys.argv[1])
only = {int(x) for x in sys.argv[2:]}  # tests limit it to their own processes
for name in os.listdir("/proc"):
    if not name.isdigit() or int(name) == os.getpid() or (only and int(name) not in only):
        continue
    try:
        with open("/proc/%s/status" % name) as f:
            caught = next((l.split()[1] for l in f if l.startswith("SigCgt:")), "0")
        if int(caught, 16) >> (sig - 1) & 1:
            os.kill(int(name), sig)
    except (OSError, ValueError):
        pass
"""


def notify_resume(cid: str, user: str, *, run: Callable[..., str] | None = None) -> None:
    """The resume signal to the session's processes that catch it (SPEC 2.15). Never kills."""
    run = run or DockerExec()
    run(cid, "sh", "-c", _SH, "sh", "", _RESUME_PY, str(RESUME_SIGNAL), user=user)


def _exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # another user's process: alive, we just may not signal it from the host
