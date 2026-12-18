# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Subprocess orchestration, GPU probing, parallel shard merging, and streaming hash save utilities."""
from __future__ import annotations

import atexit
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal as _sig
import subprocess
import sys
import time
from typing import Any

_PKG_ROOT = Path(__file__).resolve().parents[3]
_ACTIVE_SHM_DIRS: set[Path] = set()


def _cleanup_active_shm_dirs() -> None:
    for p in list(_ACTIVE_SHM_DIRS):
        shutil.rmtree(p, ignore_errors=True)
        _ACTIVE_SHM_DIRS.discard(p)


atexit.register(_cleanup_active_shm_dirs)


class MergeMode(str, Enum):
    """Explicit merge strategy for multi-GPU sharded stages (hout / sensitivity)."""

    BATCH = "batch"
    FOLLOW_CONSUME = "follow_consume"


def _on_rocm() -> bool:
    """True on a PyTorch build for AMD GPUs (does not initialize the GPU runtime)."""
    try:
        import torch
        return getattr(torch.version, "hip", None) is not None
    except Exception:
        return False


def visible_devices_var() -> str:
    """The variable that decides which GPUs a process sees. On ROCm, HIP lets a non-empty HIP_VISIBLE_DEVICES win
    over CUDA_VISIBLE_DEVICES, so it is the one to read when a wrapper has set it. (An empty HIP_VISIBLE_DEVICES,
    as used to hide the cards from CPU-only runs, falls back to CUDA_VISIBLE_DEVICES.)"""
    if _on_rocm() and os.environ.get("HIP_VISIBLE_DEVICES"):
        return "HIP_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def gpu_env(gid) -> dict[str, str]:
    """Child environment that pins one GPU: CUDA_VISIBLE_DEVICES, and on ROCm HIP_VISIBLE_DEVICES too (a
    HIP_VISIBLE_DEVICES inherited from a wrapper would otherwise override the pin)."""
    g = str(gid)
    return {"CUDA_VISIBLE_DEVICES": g, **({"HIP_VISIBLE_DEVICES": g} if _on_rocm() else {})}


def detect_visible_gpus() -> list[str]:
    """Detect visible CUDA GPU IDs WITHOUT initializing CUDA in the parent process."""
    cvd = os.environ.get(visible_devices_var())
    if cvd is not None:
        raw = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        return raw if raw else []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            found = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if found:
                return found
    except OSError:
        pass
    return []


def parse_gpus(spec: str | None, *, error_cls: type[Exception] = ValueError) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs."""
    if spec is None:
        return []
    s = str(spec).strip()
    if not s:
        return []

    vvar = visible_devices_var()
    cvd = os.environ.get(vvar)
    if cvd is not None:
        visible = list(dict.fromkeys(t.strip() for t in cvd.split(",") if t.strip()))
        if not visible:
            raise error_cls(
                f"--gpus {spec!r}: {vvar} is empty (no GPUs allocated to this process)"
            )
        if s.lower() == "auto":
            return list(visible)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if not parts:
            raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
        out: list[str] = []
        seen_logical: set[str] = set()
        seen_mapped: set[str] = set()
        for tok in parts:
            if not tok.isdigit():
                raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
            if tok in seen_logical:
                raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
            idx = int(tok)
            if idx < 0 or idx >= len(visible):
                raise error_cls(
                    f"--gpus {spec!r}: logical GPU index {idx} is out of range for "
                    f"{vvar}={cvd!r} (valid logical indices: 0..{len(visible) - 1})"
                )
            mapped = visible[idx]
            if mapped in seen_mapped:
                raise error_cls(f"--gpus {spec!r}: duplicate mapped GPU {mapped!r}")
            seen_logical.add(tok)
            seen_mapped.add(mapped)
            out.append(mapped)
        return out

    if s.lower() == "auto":
        gpus = detect_visible_gpus()
        if not gpus:
            raise error_cls("--gpus auto: no CUDA GPUs detected (pass explicit GPU IDs like --gpus 0,1 or omit --gpus)")
        return gpus
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise error_cls(f"--gpus {spec!r}: expected 'auto' or comma-separated non-negative GPU IDs (e.g. 0,1)")
    out = []
    seen: set[str] = set()
    for tok in parts:
        if not tok.isdigit():
            raise error_cls(f"--gpus {spec!r}: invalid GPU ID {tok!r} (expected non-negative integer)")
        if tok in seen:
            raise error_cls(f"--gpus {spec!r}: duplicate GPU ID {tok!r}")
        seen.add(tok)
        out.append(tok)
    return out


def query_nvidia_smi_gpus() -> dict[str, tuple[int, tuple[int, int]]]:
    """Query physical GPU ``{index_str: (free_bytes, (cc_major, cc_minor))}`` via ``nvidia-smi`` without initializing CUDA."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode != 0:
            return {}
        out: dict[str, tuple[int, tuple[int, int]]] = {}
        for ln in r.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) < 3:
                continue
            idx_s = parts[0]
            try:
                free_mib = int(float(parts[1]))
                cc_parts = parts[2].split(".")
                cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            except ValueError:
                continue
            out[idx_s] = (free_mib * (1 << 20), cc)
        return out
    except OSError:
        return {}


def compute_row_ranges(total_rows: int, n_shards: int) -> list[tuple[int, int]]:
    """Evenly partition ``total_rows`` into up to ``n_shards`` contiguous half-open ``[r0, r1)`` slices."""
    n = max(1, int(total_rows))
    k = max(1, min(int(n_shards), n))
    return [(i * n // k, (i + 1) * n // k) for i in range(k)]


def subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean child-process environment preserving repo PYTHONPATH and merging ``extra_env``."""
    env = dict(os.environ)
    pp = [str(_PKG_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(_PKG_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if extra_env:
        env.update(extra_env)
        if "CUDA_VISIBLE_DEVICES" in extra_env and (shutil.which("hipcc") is not None or Path("/opt/rocm").is_dir()):
            env["HIP_VISIBLE_DEVICES"] = str(extra_env["CUDA_VISIBLE_DEVICES"])
            env.pop("ROCR_VISIBLE_DEVICES", None)
    if sys.platform == "linux":
        if "GLIBC_TUNABLES" not in env:
            env.setdefault("MALLOC_ARENA_MAX", "2")
            env.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")
        if shutil.which("hipcc") is None and not Path("/opt/rocm").is_dir():
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def run_stage(
    modname: str,
    argv: list[str],
    *,
    extra_env: dict[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> int:
    """Execute a pipeline stage module in a clean subprocess (prevents CUDA init contamination across stages)."""
    cmd = [sys.executable, "-m", modname, *argv]
    kw = {"pass_fds": pass_fds} if pass_fds else {}
    return int(subprocess.run(cmd, env=subprocess_env(extra_env), **kw).returncode)


def spawn_stage(
    modname: str,
    argv: list[str],
    *,
    extra_env: dict[str, str] | None = None,
    pass_fds: tuple[int, ...] = (),
) -> subprocess.Popen:
    """Spawn a background child subprocess in its own process group for clean teardown of child worker pools."""
    cmd = [sys.executable, "-m", modname, *argv]
    kw: dict = {"start_new_session": True} if os.name == "posix" else {}
    if pass_fds:
        kw["pass_fds"] = pass_fds
    return subprocess.Popen(cmd, env=subprocess_env(extra_env), **kw)


def terminate_procs(procs: list[subprocess.Popen]) -> None:
    """Gracefully SIGTERM then SIGKILL child subprocesses (and their POSIX process groups)."""
    def _sig_proc(p: subprocess.Popen, sig: int) -> None:
        if os.name == "posix":
            try:
                os.killpg(p.pid, sig)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            if sig == _sig.SIGKILL:
                p.kill()
            else:
                p.terminate()
        except OSError:
            pass

    for p in procs:
        if p.poll() is None:
            _sig_proc(p, _sig.SIGTERM)
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _sig_proc(p, _sig.SIGKILL)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        elif os.name == "posix":
            _sig_proc(p, _sig.SIGKILL)


def free_disk_bytes(path: Path) -> int | None:
    """Return free bytes on the filesystem backing ``path`` (walking up to the nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return None


def is_safe_work_dir(
    work_dir: Path,
    out_dir: Path,
    protected_paths: list[Path | str] | None = None,
) -> bool:
    """Refuse to rmtree ``work_dir`` if ``out_dir`` or any input path equals or is nested inside ``work_dir`` (or root)."""
    try:
        w = work_dir.resolve()
        checks = [out_dir.resolve()]
        for p in (protected_paths or ()):
            if p is not None:
                checks.append(Path(p).resolve())
    except OSError:
        return False
    if w == w.parent:
        return False
    for target in checks:
        if w == target or w in target.parents:
            return False
    return True


def _parse_span(row_range: str | None) -> tuple[int, int] | None:
    if not row_range or ":" not in str(row_range):
        return None
    try:
        a, b = (int(x) for x in str(row_range).split(":", 1))
    except ValueError:
        return None
    return (a, b) if 0 <= a < b else None


def _safe_rmtree(target: Path, keep_root: Path) -> bool:
    """Delete ``target`` directory if it exists and is neither ``keep_root`` nor an ancestor of it."""
    if not target.is_dir():
        return False
    t_res, k_res = target.resolve(), keep_root.resolve()
    if t_res == k_res or t_res in k_res.parents:
        return False
    shutil.rmtree(target, ignore_errors=True)
    return True


def has_valid_hout_manifest(
    out_dir: Path | None,
    *,
    expected_row_range: str | None = None,
    verify_files: bool = False,
) -> bool:
    """Return True iff ``out_dir/manifest.json`` is a valid JSON object matching optional range and file inventory."""
    if out_dir is None:
        return False
    man_p = out_dir / "manifest.json"
    if not man_p.is_file():
        return False
    try:
        data = json.loads(man_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if expected_row_range is not None:
        span = _parse_span(expected_row_range)
        if span is None:
            return False
        try:
            got_r0, got_rows = int(data.get("row0", 0)), int(data.get("rows", -1))
        except (TypeError, ValueError):
            return False
        if got_r0 != span[0] or got_rows != (span[1] - span[0]):
            return False
    if verify_files:
        files = data.get("files")
        if not isinstance(files, dict) or not files:
            return False
        for fname in files:
            fp = out_dir / str(fname)
            if not fp.is_file():
                return False
    return True


def _extract_flag_value(argv: list[str], flag: str, default: str | None = None) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def _rewrite_flag_value(argv: list[str], flag: str, new_val: str) -> list[str]:
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            out.extend([flag, str(new_val)])
            replaced = True
            i += 2
        elif tok.startswith(flag + "="):
            out.append(f"{flag}={new_val}")
            replaced = True
            i += 1
        else:
            out.append(tok)
            i += 1
    if not replaced:
        out.extend([flag, str(new_val)])
    return out


def select_shm_clean_cache_dir(
    requested_dir: Path | str,
    est_cache_bytes: int | None,
    *,
    shm_root: Path = Path("/dev/shm"),
    min_headroom_mult: float = 1.5,
    work_fallback_mult: float = 1.15,
    free_bytes_fn=None,
    avail_ram_fn=None,
) -> Path | None:
    """Return a unique ``/dev/shm/fitq-clean-<hash>`` path when ``shm_root`` fits safely, else ``None``.

    Selects ``shm_root`` when either:
    - ``shm_root`` has ``>= min_headroom_mult`` (default ``1.5x``) free space for ``est_cache_bytes``, OR
    - ``shm_root`` has strictly more free space than the work filesystem containing ``requested_dir`` and
      ``>= work_fallback_mult`` (default ``1.15x``) free space (avoiding dumping onto a smaller SSD),
    provided host/cgroup available RAM (when readable) stays ``>= work_fallback_mult * est_cache_bytes``.
    """
    if os.environ.get("FITQ_SENS_NO_SHM", "").strip().lower() in ("1", "true", "yes"):
        return None
    if est_cache_bytes is None or int(est_cache_bytes) <= 0:
        return None
    root = Path(shm_root)
    if not (root.is_dir() and os.access(root, os.W_OK)):
        return None
    _free = free_disk_bytes if free_bytes_fn is None else free_bytes_fn
    free_b = _free(root)
    if free_b is None:
        return None
    est_b = int(est_cache_bytes)
    shm_free = int(free_b)
    min_fallback_b = int(float(est_b) * float(work_fallback_mult))
    has_std_headroom = shm_free >= int(float(est_b) * float(min_headroom_mult))
    if not has_std_headroom:
        if shm_free < min_fallback_b:
            return None
        work_free = _free(Path(requested_dir))
        if work_free is None or shm_free <= int(work_free):
            return None
    if avail_ram_fn is not None:
        avail_ram = avail_ram_fn()
    else:
        try:
            from fitq.convert.runner import available_host_ram_bytes

            avail_ram = available_host_ram_bytes(fallback=None)
        except Exception:
            avail_ram = None
    if avail_ram is not None and int(avail_ram) < min_fallback_b:
        return None
    from fitq.convert.runtime.ux import make_fitq_shm_dir

    tag = hashlib.sha256(str(Path(requested_dir).resolve()).encode("utf-8")).hexdigest()[:16]
    return make_fitq_shm_dir("clean", tag, shm_root=root)


def _wait_parallel_procs(
    procs: list[tuple[str, subprocess.Popen]],
    *,
    stage_name: str,
    terminate_procs_fn,
) -> int:
    bad_rc = 0
    try:
        for lbl, proc in procs:
            rc = int(proc.wait())
            if rc != 0:
                print(f"[fitq quantize] stage={stage_name} gpu={lbl} exited with code {rc}", file=sys.stderr)
                bad_rc = bad_rc or rc
                terminate_procs_fn([p for _, p in procs if p is not proc])
        return bad_rc
    except BaseException:
        terminate_procs_fn([p for _, p in procs])
        raise


def run_parallel_clean(
    mod: str,
    clean_argv: list[str],
    *,
    clean_cache_dir: Path | str,
    gpus: list[str],
    extra_env: dict[str, str] | None = None,
    adaptive_batch_rows: int = 64,
    run_stage_fn=None,
    spawn_stage_fn=None,
    terminate_procs_fn=None,
) -> int:
    """Orchestrate 3-phase multi-GPU row-sharded ``--clean-only`` (pwrite shards -> adaptive MoE waves -> atomic merge)."""
    from fitq.budget.probe_math import _AdaptiveRoutingStopper, accumulate_route_counts

    _run = run_stage if run_stage_fn is None else run_stage_fn
    _spawn = spawn_stage if spawn_stage_fn is None else spawn_stage_fn
    _term = terminate_procs if terminate_procs_fn is None else terminate_procs_fn

    cdir = Path(clean_cache_dir)
    gpu_list = [str(g) for g in gpus]
    n_g = len(gpu_list)
    if n_g <= 1:
        lead = gpu_list[0] if gpu_list else "0"
        return int(_run(mod, _rewrite_flag_value(list(clean_argv), "--clean-cache", str(cdir)),
                        extra_env={**(extra_env or {}), **gpu_env(lead)}))

    cdir.mkdir(parents=True, exist_ok=True)
    for stale_pat in (".tmp_h*.bin", "clean_shard_*.json", "clean_route_*.json"):
        for fp in cdir.glob(stale_pat):
            fp.unlink(missing_ok=True)

    base_argv = _rewrite_flag_value(list(clean_argv), "--clean-cache", str(cdir))
    print(f"[fitq quantize] stage=sensitivity building shared clean cache across {n_g} GPUs ({','.join(gpu_list)}) -> {cdir}", flush=True)

    # Phase 1: parallel row-sharded clean pass writing disjoint rows via os.pwrite
    procs_p1: list[tuple[str, subprocess.Popen]] = []
    try:
        for i, gid in enumerate(gpu_list):
            env_i = {**(extra_env or {}), **gpu_env(gid)}
            argv_i = [*base_argv, "--clean-shard", f"{i}/{n_g}"]
            procs_p1.append((gid, _spawn(mod, argv_i, extra_env=env_i)))
    except BaseException:
        _term([p for _, p in procs_p1])
        raise
    rc_p1 = _wait_parallel_procs(procs_p1, stage_name="sensitivity:clean_shard", terminate_procs_fn=_term)
    if rc_p1 != 0:
        return rc_p1

    # Phase 2: adaptive MoE routing waves across N GPUs until _AdaptiveRoutingStopper converges or pool exhausted
    shard_docs: list[dict[str, Any]] = []
    for i in range(n_g):
        sp = cdir / f"clean_shard_{i}.json"
        if not sp.is_file():
            print(f"[fitq quantize] stage=sensitivity missing {sp}", file=sys.stderr)
            return 2
        try:
            shard_docs.append(json.loads(sp.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as e:
            print(f"[fitq quantize] stage=sensitivity unreadable {sp}: {e}", file=sys.stderr)
            return 2

    ref0 = shard_docs[0]
    n_experts = int(ref0.get("n_experts") or 0)
    adapt_pool_rows = int(ref0.get("adapt_pool_rows") or 0)
    if bool(ref0.get("is_adaptive_route")) and n_experts > 0 and adapt_pool_rows > 0:
        domains = list(ref0.get("domains") or [])
        merged_rc: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
        total_rows_used = 0
        for sd in shard_docs:
            accumulate_route_counts(merged_rc, sd.get("route_counts"))
            total_rows_used += int(sd.get("route_rows_used") or 0)
        stopper = _AdaptiveRoutingStopper(n_experts=n_experts)
        should_stop, st_info = stopper.update(merged_rc)
        cursor, batch_sz = 0, max(1, int(adaptive_batch_rows))
        while not should_stop and cursor < adapt_pool_rows:
            c1 = min(adapt_pool_rows, cursor + batch_sz)
            wave_n = c1 - cursor
            sub_ranges = [(cursor + sr0, cursor + sr1) for sr0, sr1 in compute_row_ranges(wave_n, min(n_g, wave_n))]
            procs_p2: list[tuple[str, subprocess.Popen]] = []
            try:
                for k, (a0, a1) in enumerate(sub_ranges):
                    gid = gpu_list[k]
                    env_k = {**(extra_env or {}), **gpu_env(gid)}
                    argv_k = [*base_argv, "--route-only-slice", f"{a0}:{a1}"]
                    procs_p2.append((gid, _spawn(mod, argv_k, extra_env=env_k)))
            except BaseException:
                _term([p for _, p in procs_p2])
                raise
            rc_p2 = _wait_parallel_procs(procs_p2, stage_name="sensitivity:route_wave", terminate_procs_fn=_term)
            if rc_p2 != 0:
                return rc_p2
            for a0, a1 in sub_ranges:
                rp = cdir / f"clean_route_{a0}_{a1}.json"
                if not rp.is_file():
                    print(f"[fitq quantize] stage=sensitivity missing {rp}", file=sys.stderr)
                    return 2
                rdoc = json.loads(rp.read_text(encoding="utf-8"))
                accumulate_route_counts(merged_rc, rdoc.get("route_counts"))
                total_rows_used += int(rdoc.get("rows_used") or (a1 - a0))
            cursor = c1
            should_stop, st_info = stopper.update(merged_rc)
        sp_str = f"{st_info['mean_spearman']:.4f}" if st_info["mean_spearman"] is not None else "n/a"
        print(
            f"[fitq auto_sensitivity] parallel adaptive routing stopped ({st_info['reason'] or 'ceiling_or_pool_reached'}): "
            f"{total_rows_used} rows, tail<10={st_info['tail_under_min_frac']:.1%}, spearman={sp_str}",
            file=sys.stderr, flush=True,
        )

    # Phase 3: atomic rename .tmp_h*.bin -> h*.bin + cold-expert check + clean_meta.json (CPU-only, instant)
    merge_clean_argv = ["--clean-cache", str(cdir), "--clean-merge", str(n_g), "--out", str(cdir)]
    return int(_run(mod, merge_clean_argv, extra_env=extra_env))


def _replace_merge_argv(
    argv: list[str],
    new_inputs: list[str],
    *,
    out_dir: Path | None = None,
    row_range: str | None = None,
) -> list[str]:
    """Return ``merge_argv`` with its ``--merge`` input list replaced (and optional ``--out`` / ``--row-range``)."""
    out = list(argv)
    if "--merge" in out:
        m0 = out.index("--merge") + 1
        m1 = m0
        while m1 < len(out) and not str(out[m1]).startswith("-"):
            m1 += 1
        out = [*out[:m0], *[str(x) for x in new_inputs], *out[m1:]]
    if out_dir is not None:
        out = _rewrite_flag_value(out, "--out", str(out_dir))
    if row_range is not None:
        out = _rewrite_flag_value(out, "--row-range", str(row_range))
    return out


def _wave_row_span(wave_shards: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Return contiguous ``(r0, r1)`` covering ``wave_shards`` or ``None`` if unavailable/non-contiguous."""
    spans: list[tuple[int, int]] = []
    for sh in wave_shards:
        sp = _parse_span(sh.get("row_range"))
        if sp is None:
            return None
        spans.append(sp)
    if not spans:
        return None
    for (_, prev_b), (cur_a, _) in zip(spans, spans[1:]):
        if prev_b != cur_a:
            return None
    return (spans[0][0], spans[-1][1])


def run_parallel_shard_merge(
    stage: dict[str, Any], *, extra_env: dict[str, str] | None = None,
    keep_work: bool = False, error_cls: type[Exception] = ValueError,
    run_stage_fn=None, spawn_stage_fn=None, terminate_procs_fn=None,
    shm_root: Path = Path("/dev/shm"),
    deadline: float | None = None,
) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge.

    ``deadline`` (``time.time()`` value, from ``fitq quantize --max-hours``): each hout shard gets the time left as
    ``--max-minutes`` and pauses at its next checkpoint; no new wave starts with under a minute left. A paused shard
    (exit 3) lets the other shards of its wave reach their own pause, then the stage returns 3 (rerun to resume)."""
    _run = run_stage if run_stage_fn is None else run_stage_fn
    _spawn = spawn_stage if spawn_stage_fn is None else spawn_stage_fn
    _term = terminate_procs if terminate_procs_fn is None else terminate_procs_fn

    mg, mod = stage["multi_gpu"], stage["module"]
    raw_waves: list[list[dict]] = mg["waves"] if "waves" in mg else [mg["shards"]]
    waves: list[list[dict]] = [[dict(sh, argv=list(sh.get("argv") or [])) for sh in ws] for ws in raw_waves]
    is_hout = stage.get("name") == "hout"
    is_sens = stage.get("name") == "sensitivity"

    merge_argv = list(mg.get("merge_argv") or [])
    merge_out_dir = (
        Path(merge_argv[merge_argv.index("--out") + 1])
        if ("--out" in merge_argv and merge_argv.index("--out") + 1 < len(merge_argv))
        else None
    )

    eff_clean_cache_dir: Path | None = Path(mg["clean_cache_dir"]) if mg.get("clean_cache_dir") else None
    shm_clean_dir: Path | None = None
    if (
        is_sens
        and mg.get("clean_argv")
        and eff_clean_cache_dir is not None
        and not (eff_clean_cache_dir / "clean_meta.json").is_file()
    ):
        clean_argv_eff = list(mg["clean_argv"])
        model_arg = _extract_flag_value(clean_argv_eff, "--model")
        is_auto_clean = False
        if merge_out_dir is not None:
            try:
                is_auto_clean = eff_clean_cache_dir.resolve().parent == merge_out_dir.resolve()
            except OSError:
                is_auto_clean = False
        if is_auto_clean and model_arg:
            from fitq.budget.memory import estimate_sens_clean_cache_bytes

            mr_raw = _extract_flag_value(clean_argv_eff, "--max-rows")
            mt_raw = _extract_flag_value(clean_argv_eff, "--max-tokens")
            text_arg = _extract_flag_value(clean_argv_eff, "--text")
            try:
                mr_i = int(mr_raw) if mr_raw is not None else 32
                mt_i = int(mt_raw) if mt_raw is not None else 1024
            except ValueError:
                mr_i, mt_i = 32, 1024
            est_mr_i = mr_i
            if text_arg and (Path(text_arg) / "valid_mask.pt").is_file():
                # single-doc mode may scale sensitivity rows up to 2x (cap 64) to match packed active tokens
                est_mr_i = max(mr_i, min(64, mr_i * 2))
            est_cc_b = estimate_sens_clean_cache_bytes(model_arg, max_rows=est_mr_i, max_tokens=mt_i)
            cand_shm = select_shm_clean_cache_dir(eff_clean_cache_dir, est_cc_b, shm_root=shm_root)
            if cand_shm is not None:
                shm_clean_dir = cand_shm
                eff_clean_cache_dir = cand_shm
                _ACTIVE_SHM_DIRS.add(shm_clean_dir)
                clean_argv_eff = _rewrite_flag_value(clean_argv_eff, "--clean-cache", str(shm_clean_dir))
                for ws in waves:
                    for sh in ws:
                        if "--clean-cache" in sh["argv"] or any(t.startswith("--clean-cache=") for t in sh["argv"]):
                            sh["argv"] = _rewrite_flag_value(sh["argv"], "--clean-cache", str(shm_clean_dir))
                print(
                    f"[fitq quantize] stage=sensitivity using /dev/shm fast path for clean_cache "
                    f"(est {(est_cc_b or 0) / 1e9:.2f} GB) -> {shm_clean_dir}",
                    flush=True,
                )
    else:
        clean_argv_eff = list(mg.get("clean_argv") or [])

    from fitq.convert.runtime.ux import shm_signal_guard, write_shm_owner_meta
    if shm_clean_dir is not None:
        write_shm_owner_meta(shm_clean_dir, kind="clean")
    _shm_cm = shm_signal_guard((shm_clean_dir,) if shm_clean_dir is not None else ())
    _shm_cm.__enter__()
    try:
        if mg.get("clean_argv") and eff_clean_cache_dir is not None and not (eff_clean_cache_dir / "clean_meta.json").is_file():
            clean_gpus = [str(g) for g in (mg.get("gpus") or ["0"])]
            if is_sens and len(clean_gpus) > 1 and mg.get("clean_shard") != "off" and _extract_flag_value(clean_argv_eff, "--model") is not None:
                rc_clean = run_parallel_clean(
                    mod, clean_argv_eff, clean_cache_dir=eff_clean_cache_dir, gpus=clean_gpus,
                    extra_env=extra_env, run_stage_fn=_run, spawn_stage_fn=_spawn, terminate_procs_fn=_term,
                )
            else:
                lead_gpu = clean_gpus[0]
                print(f"[fitq quantize] stage={stage['name']} building shared clean cache on GPU {lead_gpu}", flush=True)
                rc_clean = _run(mod, clean_argv_eff, extra_env={**(extra_env or {}), **gpu_env(lead_gpu)})
            if rc_clean != 0:
                return rc_clean

        has_follow_state = bool(is_hout and merge_out_dir is not None and (merge_out_dir / "follow.json").is_file())
        raw_wave_spans = [_wave_row_span(ws) for ws in waves] if is_hout else []
        wave_spans: list[tuple[int, int]] = (
            [sp for sp in raw_wave_spans if sp is not None]
            if (raw_wave_spans and all(sp is not None for sp in raw_wave_spans)
                and _wave_row_span([sh for ws in waves for sh in ws]) is not None)
            else []
        )
        can_wave_fold = bool(
            is_hout and len(waves) > 1 and not keep_work and "--merge" in merge_argv
            and merge_out_dir is not None and len(wave_spans) == len(waves)
            and all(sh.get("out") for ws in waves for sh in ws)
        )
        merge_mode = (
            MergeMode.FOLLOW_CONSUME
            if (
                has_follow_state
                or can_wave_fold
                or (is_hout and len(waves) == 1 and len(waves[0]) > 1 and not keep_work
                    and "--merge" in merge_argv and all(sh.get("out") for sh in waves[0]))
            )
            else MergeMode.BATCH
        )
        follow_proc: subprocess.Popen | None = None
        folded_merge_inputs: list[str] = []
        wave_fold_dirs: list[Path] = []
        eff_merge_argv = list(merge_argv)

        start_wave = 0
        if can_wave_fold:
            assert merge_out_dir is not None
            first_r0 = wave_spans[0][0]
            highest_folded: int | None = None
            for k in range(len(waves) - 1):
                wf_k = merge_out_dir.parent / f"hout_wave_{k}"
                exp_rr_k = f"{first_r0}:{wave_spans[k][1]}"
                if (wf_k / "manifest.json").is_file():
                    if not has_valid_hout_manifest(wf_k, expected_row_range=exp_rr_k, verify_files=True):
                        raise error_cls(
                            f"hout wave fold {wf_k}: existing manifest is incomplete or does not match expected "
                            f"row range {exp_rr_k}; use a fresh --work directory"
                        )
                    highest_folded = k
            if highest_folded is not None:
                wf_hi = merge_out_dir.parent / f"hout_wave_{highest_folded}"
                wave_fold_dirs.append(wf_hi)
                for k in range(highest_folded + 1):
                    for sh in waves[k]:
                        if sh.get("out"):
                            _safe_rmtree(Path(sh["out"]), wf_hi)
                    if k < highest_folded:
                        _safe_rmtree(merge_out_dir.parent / f"hout_wave_{k}", wf_hi)
                folded_merge_inputs = [str(wf_hi)]
                start_wave = highest_folded + 1
                print(f"[fitq quantize] stage={stage['name']} waves 1..{highest_folded + 1}/{len(waves)} "
                      f"already folded -> {wf_hi} (skipping)", flush=True)

        for w_idx in range(start_wave, len(waves)):
            wave_shards = waves[w_idx]
            is_last_wave = (w_idx == len(waves) - 1)
            wave_fold_dir: Path | None = None
            fold_inputs: list[str] = []
            cum_rr: str | None = None
            if can_wave_fold and not is_last_wave:
                assert merge_out_dir is not None
                fold_inputs = [*folded_merge_inputs, *(str(sh["out"]) for sh in wave_shards)]
                if len(fold_inputs) > 1:
                    wave_fold_dir = merge_out_dir.parent / f"hout_wave_{w_idx}"
                    wave_fold_dirs.append(wave_fold_dir)
                    cum_rr = f"{wave_spans[0][0]}:{wave_spans[w_idx][1]}"
            if can_wave_fold and is_last_wave:
                eff_merge_argv = _replace_merge_argv(
                    merge_argv, [*folded_merge_inputs, *(str(sh["out"]) for sh in wave_shards)]
                )
            left_min = None if deadline is None else (deadline - time.time()) / 60.0
            if left_min is not None and left_min < 1.0:
                if follow_proc is not None:
                    _term([follow_proc])
                print(f"[fitq quantize] stage={stage['name']} time budget used up before wave {w_idx + 1}/{len(waves)}: "
                      "paused (exit 3)", file=sys.stderr)
                return 3
            if len(waves) > 1:
                print(f"[fitq quantize] stage={stage['name']} wave={w_idx + 1}/{len(waves)} shards={len(wave_shards)}", flush=True)
            procs: list[tuple[str, dict, subprocess.Popen]] = []
            wave_follow_proc: subprocess.Popen | None = None
            wave_merge_argv: list[str] | None = None
            if wave_fold_dir is not None:
                assert cum_rr is not None
                wave_merge_argv = _replace_merge_argv(
                    merge_argv, fold_inputs, out_dir=wave_fold_dir, row_range=cum_rr,
                )
            try:
                for sh in wave_shards:
                    s_out = sh.get("out")
                    if is_hout and s_out and (man_p := Path(s_out) / "manifest.json").is_file():
                        try:
                            man = json.loads(man_p.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError) as e:
                            raise error_cls(f"hout shard {s_out}: unreadable manifest.json ({e})") from None
                        if not isinstance(man, dict):
                            raise error_cls(f"hout shard {s_out}: manifest.json must be a JSON object")
                        rr = sh.get("row_range")
                        if rr and ":" in str(rr):
                            try:
                                want_r0, want_r1 = (int(x) for x in str(rr).split(":", 1))
                                got_r0, got_rows = int(man.get("row0", 0)), int(man.get("rows", -1))
                            except (TypeError, ValueError) as e:
                                raise error_cls(f"hout shard {s_out}: malformed row0/rows in manifest.json ({e})") from None
                            if got_r0 != want_r0 or got_rows != (want_r1 - want_r0):
                                raise error_cls(
                                    f"hout shard {s_out}: existing manifest covers row0={got_r0} rows={got_rows} "
                                    f"but wave plan expects {want_r0}:{want_r1}; use a fresh --work directory"
                                )
                        continue
                    if not is_hout and s_out and sh.get("shard") and "/" in str(sh["shard"]):
                        si_s, sn_s = str(sh["shard"]).split("/", 1)
                        if (sf_p := Path(s_out) / f"shard_{si_s}_of_{sn_s}.json").is_file():
                            try:
                                json.loads(sf_p.read_text(encoding="utf-8"))
                                continue
                            except (OSError, json.JSONDecodeError):
                                pass
                    env_i = dict(extra_env or {})
                    gid = sh.get("gpu")
                    if gid is not None:
                        env_i.update(gpu_env(gid))
                    sh_argv = (_rewrite_flag_value(sh["argv"], "--max-minutes", f"{max(left_min, 0.01):.2f}")
                               if (is_hout and left_min is not None) else sh["argv"])
                    procs.append((str(gid) if gid is not None else "cpu/default", sh, _spawn(mod, sh_argv, extra_env=env_i or None)))
                if wave_merge_argv is not None and procs:
                    wf_argv = _rewrite_flag_value(wave_merge_argv, "--merge-procs", "1")
                    wave_follow_proc = _spawn(mod, [*wf_argv, "--follow", "--consume", "--poll-sec", "15", "--max-minutes", "0"], extra_env=extra_env)
                elif is_last_wave and merge_mode == MergeMode.FOLLOW_CONSUME and procs:
                    ff_argv = _rewrite_flag_value(eff_merge_argv, "--merge-procs", "1")
                    follow_proc = _spawn(mod, [*ff_argv, "--follow", "--consume", "--poll-sec", "15", "--max-minutes", "0"], extra_env=extra_env)
                bad_rc, paused = 0, False
                for lbl, _sh, proc in procs:
                    rc = proc.wait()
                    if rc == 3:   # paused at the time budget: the others pause at their own checkpoint, keep them
                        print(f"[fitq quantize] stage={stage['name']} gpu={lbl} paused (exit 3)", file=sys.stderr)
                        paused = True
                    elif rc != 0:
                        print(f"[fitq quantize] stage={stage['name']} gpu={lbl} exited with code {rc}", file=sys.stderr)
                        bad_rc = bad_rc or rc
                        aux = [p for p in (follow_proc, wave_follow_proc) if p is not None]
                        _term([p for _, _, p in procs if p is not proc] + aux)
                if bad_rc != 0:
                    return bad_rc
                if paused:
                    aux = [p for p in (follow_proc, wave_follow_proc) if p is not None]
                    if aux:
                        _term(aux)
                    return 3
            except BaseException:
                aux = [p for p in (follow_proc, wave_follow_proc) if p is not None]
                _term([p for _, _, p in procs] + aux)
                raise
            if is_hout:
                for sh in wave_shards:
                    if (s_out := sh.get("out")) and (Path(s_out) / "work").is_dir() and (Path(s_out) / "manifest.json").is_file():
                        shutil.rmtree(Path(s_out) / "work", ignore_errors=True)
            if wave_fold_dir is not None and wave_merge_argv is not None:
                if wave_follow_proc is not None:
                    try:
                        wave_rc = int(wave_follow_proc.wait())
                    except BaseException:
                        _term([wave_follow_proc])
                        raise
                else:
                    wf_idle = _rewrite_flag_value(wave_merge_argv, "--merge-procs", "2")
                    wave_rc = _run(mod, [*wf_idle, "--follow", "--consume", "--poll-sec", "5", "--max-minutes", "0"], extra_env=extra_env)
                if wave_rc != 0:
                    return wave_rc
                if not has_valid_hout_manifest(wave_fold_dir, expected_row_range=cum_rr, verify_files=True):
                    raise error_cls(
                        f"hout wave fold {wave_fold_dir}: missing, incomplete, or mismatched manifest for {cum_rr}"
                    )
                w_removed = sum(_safe_rmtree(Path(src_s), wave_fold_dir) for src_s in fold_inputs)
                print(f"[fitq quantize] folded hout wave {w_idx + 1}/{len(waves)} into {wave_fold_dir} "
                      f"and cleaned up {w_removed} input dir(s)", flush=True)
                folded_merge_inputs = [str(wave_fold_dir)]
            elif can_wave_fold and not is_last_wave:
                folded_merge_inputs.extend(str(sh["out"]) for sh in wave_shards)

        if follow_proc is not None:
            try:
                merge_rc = int(follow_proc.wait())
            except BaseException:
                _term([follow_proc])
                raise
        elif merge_mode == MergeMode.FOLLOW_CONSUME:
            merge_rc = _run(mod, [*eff_merge_argv, "--follow", "--consume", "--poll-sec", "5", "--max-minutes", "0"], extra_env=extra_env)
        else:
            merge_rc = _run(mod, eff_merge_argv, extra_env=extra_env)

        if merge_rc == 0 and is_hout and has_valid_hout_manifest(merge_out_dir, verify_files=True):
            assert merge_out_dir is not None
            removed = sum(
                _safe_rmtree(cand, merge_out_dir)
                for cand in [*(Path(sh["out"]) for ws in waves for sh in ws if sh.get("out")), *wave_fold_dirs]
            )
            if removed:
                print(f"[fitq quantize] cleaned up {removed} merged hout shard dir(s) after verifying {merge_out_dir / 'manifest.json'}", flush=True)
        if merge_rc == 0 and is_sens and merge_out_dir is not None:
            sens_p = merge_out_dir / "sensitivity.json"
            sens_ok = False
            if sens_p.is_file():
                try:
                    sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
                    sens_ok = isinstance(sens_doc, dict) and bool(sens_doc.get("units"))
                except (OSError, json.JSONDecodeError):
                    sens_ok = False
            if sens_ok:
                merged_res, removed = merge_out_dir.resolve(), 0
                to_clean: list[Path] = []
                if eff_clean_cache_dir is not None:
                    to_clean.append(eff_clean_cache_dir)
                if mg.get("clean_cache_dir") and Path(mg["clean_cache_dir"]) != eff_clean_cache_dir:
                    to_clean.append(Path(mg["clean_cache_dir"]))
                for wave_shards in waves:
                    for sh in wave_shards:
                        if sh.get("out"):
                            to_clean.append(Path(sh["out"]))
                for c_path in to_clean:
                    if not c_path.is_dir():
                        continue
                    c_res = c_path.resolve()
                    if c_res != merged_res and c_res not in merged_res.parents:
                        shutil.rmtree(c_path, ignore_errors=True)
                        removed += 1
                if removed:
                    print(f"[fitq quantize] cleaned up {removed} sensitivity transient dir(s) after verifying {sens_p}", flush=True)
        return merge_rc
    finally:
        _shm_cm.__exit__(None, None, None)
        if shm_clean_dir is not None:
            shutil.rmtree(shm_clean_dir, ignore_errors=True)
            _ACTIVE_SHM_DIRS.discard(shm_clean_dir)


def atomic_hash_torch_save(obj: Any, dst_path: Path, *, tmp_path: Path | None = None) -> str:
    """Save ``obj`` via ``torch.save`` while hashing bytes in-memory, then atomically replace ``dst_path``."""
    import torch

    dst = Path(dst_path)
    tmp = Path(tmp_path) if tmp_path is not None else dst.with_name(dst.name + ".tmp")
    h = hashlib.sha256()

    class _HashWriter:
        def __init__(self, fh):
            self._f = fh
        def write(self, b):
            h.update(b)
            return self._f.write(b)
        def flush(self):
            return self._f.flush()
        def tell(self):
            return self._f.tell()

    with open(tmp, "wb") as fh:
        torch.save(obj, _HashWriter(fh))
    os.replace(tmp, dst)
    return h.hexdigest()
