# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Host hidden-state streams, disk-floor checks, atomic claims, worker registry, and part persistence."""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import time
from enum import Enum
from pathlib import Path

import torch


# ----------------------------------------------------------------------------------------------------------------------
# host storage of the streams
# ----------------------------------------------------------------------------------------------------------------------
def file_tensor(path: Path, shape, dtype) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= int(s)
    nbytes = n * torch.empty((), dtype=dtype).element_size()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size != nbytes:
        with open(path, "wb") as f:
            f.truncate(nbytes)
    return torch.from_file(str(path), shared=True, size=n, dtype=dtype).view(*shape)


class Stream:
    """Hidden states [N, S, D] of one token set, ping-pong files (parity) in the work directory. The capture reads and
    writes them through fitq.convert.runtime.streamio (threads, large reads and writes); the rest reads the memory-mapped h[p].
    root: one directory for both parities, or {0: DIR0, 1: DIR1} (--stream-dirs). created[p]: the file of parity p
    was made (or resized) by this process, i.e. it held no earlier layer's rows."""

    def __init__(self, root, name: str, ids: torch.Tensor, D: int, dtype, *, valid_mask: torch.Tensor | None = None):
        self.roots = {p: Path(root[p] if isinstance(root, dict) else root) for p in (0, 1)}
        self.name, self.ids = name, ids
        self.valid_mask = valid_mask
        shape = [ids.shape[0], ids.shape[1], D]
        self.nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        self.created = {p: not self.path(p).exists() or self.path(p).stat().st_size != self.nbytes for p in (0, 1)}
        self.h = {p: file_tensor(self.path(p), shape, dtype) for p in (0, 1)}

    def path(self, p: int) -> Path:
        return self.roots[p] / f"{self.name}.h{p}.bin"

    @property
    def N(self):
        return self.ids.shape[0]


PLACEMENT = "placement.json"   # <transient>/streams/placement.json: the run's stream directories (--stream-dirs)


def stream_roots(spec: str | None, tdir: Path) -> dict:
    """--stream-dirs DIR0,DIR1 -> {0: DIR0, 1: DIR1} (absolute); None -> <transient>/streams for both"""
    if spec is None:
        return {0: Path(tdir) / "streams", 1: Path(tdir) / "streams"}
    parts = [s for s in spec.split(",")]
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"--stream-dirs {spec!r}: two directories DIR0,DIR1 (parity 0, parity 1)")
    return {p: Path(d).resolve() for p, d in enumerate(parts)}


def check_placement(tdir: Path, roots: dict) -> None:
    """The run's stream placement, recorded at its first start (<transient>/streams/placement.json, tmp + rename): a
    later process (resumed lead, --worker) with other directories is refused (it would read empty files as the
    previous layer's rows)."""
    want = {f"h{p}": str(Path(roots[p]).resolve()) for p in (0, 1)}
    rec = Path(tdir) / "streams" / PLACEMENT
    if rec.exists():
        have = json.loads(rec.read_text())
        if have != want:
            raise SystemExit(f"--stream-dirs: this run's stream files are placed {have} ({rec}), this process asks "
                             f"for {want}: give the run's own directories (a resumed run's streams stay where they are)")
        return
    rec.parent.mkdir(parents=True, exist_ok=True)
    tmp = rec.with_name(f"{PLACEMENT}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(want))
    os.replace(tmp, rec)


def parse_floor(s: str) -> tuple:
    """--disk-floor DIR=GB -> (DIR, GB)"""
    d, sep, gb = s.rpartition("=")
    try:
        v = float(gb)
    except ValueError:
        v = -1.0
    if not sep or not d or not (0 <= v < float("inf")):
        raise SystemExit(f"--disk-floor {s!r}: DIR=GB with GB >= 0 (e.g. /var/tmp/run=100)")
    return Path(d), v


def unallocated(p: Path, nbytes: int) -> int:
    """bytes of a (sparse) file of final size nbytes not yet allocated on its drive"""
    try:
        return max(0, nbytes - p.stat().st_blocks * 512)
    except FileNotFoundError:
        return nbytes


def floor_shortfalls(floors: list, todo: list) -> list:
    """--disk-floor: the floors not met. floors [(DIR, GB)]; todo [(PATH, bytes still to be written there)]. Per drive
    (the st_dev of each DIR): free < the largest floor on it + every todo byte whose PATH is on it. -> messages"""
    drives = {}
    for d, gb in floors:
        d.mkdir(parents=True, exist_ok=True)
        e = drives.setdefault(os.stat(d).st_dev, [d, 0.0, 0])
        e[1] = max(e[1], gb)
    for p, n in todo:
        q = Path(p)
        while not q.exists():
            q = q.parent
        e = drives.get(os.stat(q).st_dev)
        if e is not None:
            e[2] += n
    out = []
    for d, gb, n in drives.values():
        free = shutil.disk_usage(d).free
        if free < gb * 1e9 + n:
            out.append(f"{d}: {free / 1e9:.1f} GB free < floor {gb:g} GB + {n / 1e9:.1f} GB the run still writes there")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# card workers (--expert-workers lead, --worker processes): claims, the dense task, the pipelined lead's window
# ----------------------------------------------------------------------------------------------------------------------
def proc_start(pid: int) -> str | None:
    """the process's start time (Linux /proc/<pid>/stat field 22, clock ticks since boot): with the pid it names one
    process (a reused pid has another start time); None where /proc is not there"""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def pid_alive(pid: int) -> bool:
    """the process runs on this host: it exists and is not a zombie (an exited child its parent has not reaped yet:
    it holds no card and writes nothing; capshard_proof found a dead worker's claim kept 'busy' by its zombie)"""
    try:
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)                                  # existence check only, no signal sent
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim_owner(p: Path) -> str:
    """'me' / 'busy' / 'stale' of a claim file {host, pid, start}: stale = its process is no longer alive on this host
    (pid gone or a zombie, or the pid now names another process: its start time differs). Liveness only, no timeout:
    a live claimer's claim is never stale, however long its chunk takes."""
    try:
        d = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return "busy"                                   # written by a claimer of a tree before atomic claims
    if d.get("host") != platform.node():
        return "busy"
    pid, start = int(d["pid"]), d.get("start")
    now = proc_start(pid)
    if start is not None and now is not None and now != start:
        return "stale"                                  # the pid was reused: the claimer is gone
    if pid == os.getpid():
        return "me"
    return "busy" if pid_alive(pid) else "stale"


class RunRole(str, Enum):
    """Explicit execution role of a converter process (resolved once at startup)."""
    LEAD_CONVERT = "lead_convert"
    LEAD_RECORD = "lead_record"
    LEAD_ROUND_FROM = "lead_round_from"
    LEAD_DENSE_ONLY = "lead_dense_only"
    WORKER = "worker"
    SWAP_VERIFY = "swap_verify"


class RunPhase(str, Enum):
    """Single-source-of-truth lifecycle phase persisted in state.json for lead resume & worker exit."""
    HOUT = "hout"
    TRUNK = "trunk"
    DRAIN_PENDING = "drain_pending"
    MTP = "mtp"
    TABLES = "tables"
    HEAD = "head"
    WRITE = "write"
    DONE = "done"
    RECORDED = "recorded"
    DENSE_CHECKED = "dense_checked"


class LayerStatus(str, Enum):
    """Per-layer lifecycle status tracked in state['layers']."""
    UNCAPTURED = "uncaptured"
    LOOP_PARTIAL = "loop_partial"
    CAPTURED_PENDING = "captured_pending"
    ASSEMBLED = "assembled"


WORKER_EXIT_PHASES = frozenset({
    RunPhase.WRITE.value,
    RunPhase.DONE.value,
    RunPhase.RECORDED.value,
    RunPhase.DENSE_CHECKED.value,
})


def resolve_run_role(a) -> RunRole:
    """Resolve the converter's single explicit RunRole from parsed CLI args."""
    if getattr(a, "worker", False):
        if getattr(a, "swap_verify", None) is not None:
            return RunRole.SWAP_VERIFY
        return RunRole.WORKER
    if getattr(a, "record_to", None):
        return RunRole.LEAD_RECORD
    if getattr(a, "round_from", None):
        return RunRole.LEAD_ROUND_FROM
    if getattr(a, "dense_only", False):
        return RunRole.LEAD_DENSE_ONLY
    return RunRole.LEAD_CONVERT


class TaskStatus(str, Enum):
    OPEN = "open"
    CLAIMED_SELF = "claimed_self"
    CLAIMED_OTHER = "claimed_other"
    STALE = "stale"
    DONE = "done"


def task_status(claim_path: Path, done_paths) -> TaskStatus:
    """Unified state of a distributed task backed by `claim_path` and one or more completion files `done_paths`."""
    paths = [done_paths] if isinstance(done_paths, (str, Path)) else list(done_paths)
    if paths and all(Path(dp).exists() for dp in paths):
        return TaskStatus.DONE
    cp = Path(claim_path)
    if not cp.exists():
        return TaskStatus.OPEN
    owner = claim_owner(cp)
    if owner == "me":
        return TaskStatus.CLAIMED_SELF
    if owner == "stale":
        return TaskStatus.STALE
    return TaskStatus.CLAIMED_OTHER


def is_claimable(claim_path: Path, done_paths) -> bool:
    """True when this process may claim or resume the task (OPEN, CLAIMED_SELF, or STALE)."""
    return task_status(claim_path, done_paths) in (TaskStatus.OPEN, TaskStatus.CLAIMED_SELF, TaskStatus.STALE)


def claim_file(p: Path) -> bool:
    """Claims a task: True when this process holds p (new, held already, or a stale claim taken over), False while
    another live process holds it or if the task directory was removed concurrently by completed-layer cleanup. Check
    and takeover run under an exclusive lock of the directory (<dir>/.claims.lock, fcntl.flock) so two processes that
    both find a claim stale cannot both take it over concurrently. The claim is written atomically (tmp + rename) so
    readers never see a partial file."""
    import fcntl
    try:
        with open(p.parent / ".claims.lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                if not p.parent.is_dir():
                    return False
                if p.exists():
                    o = claim_owner(p)
                    if o == "me":
                        return True
                    if o == "busy":
                        return False
                tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"host": platform.node(), "pid": os.getpid(), "start": proc_start(os.getpid())}))
                os.replace(tmp, p)
                return True
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    except FileNotFoundError:
        return False


def clear_foreign_claims(work: Path) -> list[tuple[Path, str]]:
    """Remove valid JSON ``.claim`` files under ``work`` whose ``host`` differs from ``platform.node()``.

    Caller MUST hold exclusive local ownership of ``work`` (``fitq quantize`` work lock); never call on a
    multi-host shared work directory with live remote ``--worker`` processes. Returns ``[(path, foreign_host), ...]``.
    """
    import fcntl

    me = platform.node()
    work = Path(work)
    dirs: list[Path] = []
    if (layers := work / "layers").is_dir():
        dirs.extend(sorted(p for p in layers.glob("*.parts") if p.is_dir()))
    if (cap := work / "capshard").is_dir():
        dirs.extend(sorted(p for p in cap.iterdir() if p.is_dir()))
    removed: list[tuple[Path, str]] = []
    for d in dirs:
        claims = sorted(d.glob("*.claim"))
        if not claims:
            continue
        try:
            with open(d / ".claims.lock", "a") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                try:
                    for p in claims:
                        try:
                            doc = json.loads(p.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            continue
                        host = doc.get("host") if isinstance(doc, dict) else None
                        if isinstance(host, str) and host and host != me:
                            try:
                                p.unlink()
                                removed.append((p, host))
                            except FileNotFoundError:
                                pass
                finally:
                    fcntl.flock(lk, fcntl.LOCK_UN)
        except OSError:
            continue
    return removed


WORKERS_DIR = "workers"   # <work>/workers/<host>.<pid>.json: the run's --worker processes (the pipelined lead's rule)


def worker_beat(work: Path, t_start: float) -> None:
    """A --worker's registry entry {host, pid, start, t_start, t_active}: written when it starts and whenever it claims
    or saves work (t_active = now), atomically (tmp + rename)."""
    d = Path(work) / WORKERS_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{platform.node()}.{os.getpid()}.json"
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps({"host": platform.node(), "pid": os.getpid(), "start": proc_start(os.getpid()),
                               "t_start": t_start, "t_active": time.time()}))
    os.replace(tmp, p)


def live_workers(work: Path, minutes: float, now: float | None = None) -> list:
    """The registry entries of the run's --worker processes that are alive on this host (pid alive and not a zombie,
    its start time the registered one) and started or claimed / saved work within the last `minutes` minutes."""
    d, now, out = Path(work) / WORKERS_DIR, time.time() if now is None else now, []
    for p in sorted(d.glob("*.json")) if d.exists() else ():
        try:
            e = json.loads(p.read_text())
            pid = int(e["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if e.get("host") != platform.node() or not pid_alive(pid):
            continue
        st = proc_start(pid)
        if e.get("start") is not None and st is not None and st != e["start"]:
            continue   # the pid names another process now
        if now - max(float(e.get("t_start", 0)), float(e.get("t_active", 0))) < minutes * 60:
            out.append(e)
    return out


def registered_since(work: Path, t0: float) -> bool:
    """a --worker of this host registered at or after t0 (its entry's t_start; alive or not)"""
    d = Path(work) / WORKERS_DIR
    for p in sorted(d.glob("*.json")) if d.exists() else ():
        try:
            e = json.loads(p.read_text())
            if e.get("host") == platform.node() and float(e["t_start"]) >= t0:
                return True
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return False


def lead_may_claim(work: Path, minutes: float, t0: float | None = None, grace: float = 0.0,
                   now: float | None = None, since: float | None = None) -> bool:
    """--pipeline lead: it takes a dense task or an expert chunk itself only when no live card worker started, claimed
    or saved work, or polled for work (an idle worker beats once a minute) within `minutes` (or none is alive): a live
    worker takes open work within its next poll. Grace (--lead-claim-grace-min): while no worker has registered since
    the lead's start t0 (e.g. a restart or a run script that launches workers once the first calls exist), the lead
    waits `grace` minutes counted from `since` (when it first found open work; default t0). A worker that registered
    and later exited leaves open work to the lead. minutes <= 0 allows the lead to claim immediately."""
    if minutes <= 0:
        return True
    now = time.time() if now is None else now
    if live_workers(work, minutes, now):
        return False
    if t0 is None or grace <= 0 or registered_since(work, t0):
        return True
    return now - (t0 if since is None else since) >= grace * 60


def same_obj(x, y) -> bool:
    """content equality of two saved parts (tensors bit for bit with dtype and shape; dicts, lists, tuples, records
    by their fields): torch.save's bytes differ between two saves of the same object (its serialization id)"""
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        return (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and x.dtype == y.dtype
                and x.shape == y.shape and torch.equal(x, y))
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same_obj(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(same_obj(u, v) for u, v in zip(x, y))
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return same_obj(vars(x), vars(y))
    return bool(x == y) if not (isinstance(x, float) and x != x) else y != y


def save_part(path: Path, obj) -> str:
    """A part saved by one of possibly several processes: written to a tmp name of this process, then linked in only
    if the part does not exist yet (os.link: create-if-absent, atomic), so a part once there is never replaced while
    the lead may be reading it. 'saved' | 'same' (another process saved it first, same content: this copy dropped) |
    'conflict' (saved first with DIFFERENT content: the first one stays; <path>.conflict.json records it)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    try:
        os.link(tmp, path)
    except FileExistsError:
        tmp.unlink()
        if same_obj(obj, torch.load(path, map_location="cpu", weights_only=False)):
            return "same"
        rec = path.with_name(path.name + ".conflict.json")
        rec.write_text(json.dumps({"kept": "the first copy linked in", "dropped_by":
                                   {"host": platform.node(), "pid": os.getpid()}}))
        return "conflict"
    tmp.unlink()
    return "saved"


def save_dense_task(p: Path, hres: dict) -> None:
    """--pipeline: a captured layer's dense task (<transient>/capture/L###.dense.pt = {'hres': HessianHooks.result()},
    host fp32 tensors and plain dicts, pickled exactly), written atomically next to its expert calls."""
    torch.save({"hres": hres}, p.with_name(p.name + ".tmp"))
    os.replace(p.with_name(p.name + ".tmp"), p)


def load_dense_task(p: Path) -> dict | None:
    """The hres of a dense task; None when the file is gone (the layer was assembled, or the task was never written)."""
    try:
        return torch.load(p, weights_only=False)["hres"]
    except FileNotFoundError:
        return None


RECORDING = "recording.json"   # --record-to: {format, inputs, converter, layers: {L###: {coverage, calls, ...}}}


def recording_manifest(d: Path) -> dict | None:
    """A recording's manifest (--record-to / --round-from), None when there is none."""
    try:
        return json.loads((Path(d) / RECORDING).read_text())
    except FileNotFoundError:
        return None


def record_layer(d: Path, inputs: dict, converter: dict, name: str, entry: dict) -> None:
    """Adds one recorded layer to the recording's manifest (written atomically after its files): a recording made from
    other inputs is refused, an existing entry of the layer replaced (a re-recording)."""
    man = recording_manifest(d) or {"format": "fitq.recording/1", "inputs": inputs, "converter": converter,
                                    "layers": {}}
    if man["inputs"] != inputs:
        raise SystemExit(f"--record-to {d}: holds a recording of other inputs; record into a new directory")
    man["layers"][name] = entry
    tmp = Path(d) / f"{RECORDING}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True))
    os.replace(tmp, Path(d) / RECORDING)


def restore_layer_stats(state: dict, layers: Path, todo, layers_prefix: str, *, mtp_prefix: str | None = None) -> list:
    """Decoder layers (and MTP) assembled after the lead's last state save (a kill or budget exit between the assembly
    and the save): their stats (state['stats'], meta.stats) are put back from <work>/layers/L###.pt['stats'] (or
    MTP.pt['stats']). Only layers with a file and no stats key at all are read. Returns those layer labels."""
    pre = layers_prefix
    have = {int(k[len(pre):].split(".", 1)[0]) for k in state["stats"] if k.startswith(pre)
            and k[len(pre):].split(".", 1)[0].isdigit()}
    got: list = []
    for j in todo:
        p = layers / f"L{j:03d}.pt"
        if j not in have and p.exists():
            state["stats"].update(torch.load(p, weights_only=False)["stats"])
            state.setdefault("layers", {})[str(j)] = LayerStatus.ASSEMBLED.value
            got.append(j)
    mtp_p = layers / "MTP.pt"
    if mtp_prefix and mtp_p.exists():
        has_mtp_stats = any(k.startswith(mtp_prefix) for k in state["stats"])
        if not has_mtp_stats:
            state["stats"].update(torch.load(mtp_p, weights_only=False)["stats"])
            state.setdefault("layers", {})["MTP"] = LayerStatus.ASSEMBLED.value
            got.append("MTP")
    return got


def pipeline_wait(pending: list, K: int, work, assemble, idle) -> None:
    """--pipeline K lead: while >= K captured layers are open (pending = captured, not assembled), assemble any
    completed layer immediately and claim open work on ANY pending layer (oldest first) instead of HOL-blocking on
    `min(pending)` while another worker finishes its last chunk; call `idle()` only when nothing completed and no
    pending layer has open work. K = 1 after the last capture drains all open layers."""
    while pending and len(pending) >= K:
        progressed = False
        for j in sorted(pending):
            if j not in pending:
                continue
            before = len(pending)
            assemble(j)
            if len(pending) < before:
                progressed = True
            if len(pending) < K:
                return
        for j in sorted(pending):
            if j not in pending:
                continue
            if work(j):
                progressed = True
                assemble(j)
                break
            before = len(pending)
            assemble(j)
            if len(pending) < before:
                progressed = True
                if len(pending) < K:
                    return
        if pending and len(pending) >= K and not progressed:
            idle()
