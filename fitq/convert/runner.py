# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Shared layer-streaming runner utilities for conversion, H_out, sensitivity, and evaluation.

Single source of truth for:
  - Host RAM (/proc/meminfo + cgroup v2/v1) and CUDA VRAM probing + memory cleanup
  - Background 1-layer-ahead safetensors prefetching + optional VRAM/host-RAM loop caching
  - Architecture schedule / looped / history detection & layer-application execution
  - Checkpoint parameter matching (``checkpoint_local`` inversion + ``checkpoint_renames``)
  - MoE routing-hook capture (``RoutingTap``), expert input extraction, and cold-expert coverage checks
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
from dataclasses import dataclass
import gc
import inspect
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap
import torch.nn as nn
import torch.nn.functional as F

_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_CGROUP_V1_MEM_ROOT = Path("/sys/fs/cgroup/memory")
_CGROUP_V2_MAX_PATH = _CGROUP_V2_ROOT / "memory.max"
_CGROUP_V2_CUR_PATH = _CGROUP_V2_ROOT / "memory.current"
_CGROUP_V1_LIM_PATH = _CGROUP_V1_MEM_ROOT / "memory.limit_in_bytes"
_CGROUP_V1_USE_PATH = _CGROUP_V1_MEM_ROOT / "memory.usage_in_bytes"


def _cgroup_headroom(lim_p: Path, cur_p: Path) -> int | None:
    try:
        if lim_p.is_file() and cur_p.is_file():
            raw_lim, raw_cur = lim_p.read_text(encoding="utf-8").strip(), cur_p.read_text(encoding="utf-8").strip()
            if raw_lim.isdigit() and raw_cur.isdigit():
                lim, cur = int(raw_lim), int(raw_cur)
                if 0 < lim < (1 << 60):
                    return max(0, lim - cur)
    except OSError:
        pass
    return None


def _walk_cgroup_headrooms(leaf_dir: Path, root_dir: Path, lim_name: str, cur_name: str) -> list[int]:
    """Collect headroom from ``leaf_dir`` up to ``root_dir`` (catches systemd scopes, Slurm jobs, and parent slices)."""
    out: list[int] = []
    try:
        root_res = root_dir.resolve()
        cur_dir = leaf_dir.resolve()
    except OSError:
        return out
    seen: set[Path] = set()
    while cur_dir not in seen:
        seen.add(cur_dir)
        if (hr := _cgroup_headroom(cur_dir / lim_name, cur_dir / cur_name)) is not None:
            out.append(hr)
        if cur_dir == root_res or cur_dir.parent == cur_dir:
            break
        try:
            cur_dir.relative_to(root_res)
        except ValueError:
            break
        cur_dir = cur_dir.parent
    return out


def _proc_self_cgroup_headrooms(
    proc_cgroup_path: Path, v2_root: Path, v1_mem_root: Path,
) -> list[int]:
    """Parse ``/proc/self/cgroup`` and collect memory headroom along the process's actual v2/v1 cgroup ancestry."""
    out: list[int] = []
    try:
        if not proc_cgroup_path.is_file():
            return out
        lines = proc_cgroup_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return out
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        _hid, controllers, rel_raw = parts
        rel = rel_raw.strip().lstrip("/")
        if controllers == "":
            leaf = (v2_root / rel) if rel else v2_root
            out.extend(_walk_cgroup_headrooms(leaf, v2_root, "memory.max", "memory.current"))
        elif "memory" in controllers.split(","):
            leaf = (v1_mem_root / rel) if rel else v1_mem_root
            out.extend(_walk_cgroup_headrooms(leaf, v1_mem_root, "memory.limit_in_bytes", "memory.usage_in_bytes"))
    return out


_BYTE_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_BYTE_SIZE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1 << 10,
    "kb": 1 << 10,
    "kib": 1 << 10,
    "m": 1 << 20,
    "mb": 1 << 20,
    "mib": 1 << 20,
    "g": 1 << 30,
    "gb": 1 << 30,
    "gib": 1 << 30,
    "t": 1 << 40,
    "tb": 1 << 40,
    "tib": 1 << 40,
}


def parse_byte_size(spec: str | int) -> int:
    """Parse a positive byte size string (e.g. ``'64G'``, ``'48.5GiB'``, ``'512M'``, or integer bytes)."""
    if isinstance(spec, bool):
        raise ValueError(f"invalid byte size {spec!r}: expected positive size like '64G'")
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"byte size must be > 0, got {spec}")
        return int(spec)
    raw = str(spec).strip()
    m = _BYTE_SIZE_RE.match(raw)
    if not m:
        raise ValueError(f"invalid byte size {spec!r}: expected positive number with optional B/K/M/G/T suffix (e.g. '64G')")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if not math.isfinite(val) or val <= 0.0 or unit not in _BYTE_SIZE_UNITS:
        raise ValueError(f"invalid byte size {spec!r}: unsupported unit or non-positive value")
    out = int(val * _BYTE_SIZE_UNITS[unit])
    if out <= 0:
        raise ValueError(f"byte size must be > 0, got {spec!r}")
    return out


def available_host_ram_bytes(
    *, meminfo_path: Path | None = None, cgroup_v2_max: Path | None = None,
    cgroup_v2_cur: Path | None = None, cgroup_v1_lim: Path | None = None,
    cgroup_v1_use: Path | None = None, proc_cgroup_path: Path | None = None,
    cgroup_v2_root: Path | None = None, cgroup_v1_mem_root: Path | None = None,
    fallback: int | None = 8 * (1 << 30),
    use_sysconf_fallback: bool = False,
    max_host_ram_bytes: int | None = None,
) -> int | None:
    """Return conservative available host RAM in bytes (min of /proc/meminfo, cgroup headroom, and optional user cap)."""
    mi_p = _PROC_MEMINFO_PATH if meminfo_path is None else Path(meminfo_path)
    candidates: list[int] = []
    try:
        if mi_p.is_file():
            for ln in mi_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemAvailable:"):
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        candidates.append(int(parts[1]) * 1024)
                    break
    except OSError:
        pass
    explicit_cg_paths = any(p is not None for p in (cgroup_v2_max, cgroup_v2_cur, cgroup_v1_lim, cgroup_v1_use))
    for lp, cp in (
        (_CGROUP_V2_MAX_PATH if cgroup_v2_max is None else Path(cgroup_v2_max),
         _CGROUP_V2_CUR_PATH if cgroup_v2_cur is None else Path(cgroup_v2_cur)),
        (_CGROUP_V1_LIM_PATH if cgroup_v1_lim is None else Path(cgroup_v1_lim),
         _CGROUP_V1_USE_PATH if cgroup_v1_use is None else Path(cgroup_v1_use)),
    ):
        if (hr := _cgroup_headroom(lp, cp)) is not None:
            candidates.append(hr)
    if (not explicit_cg_paths) or proc_cgroup_path is not None:
        candidates.extend(_proc_self_cgroup_headrooms(
            _PROC_CGROUP_PATH if proc_cgroup_path is None else Path(proc_cgroup_path),
            _CGROUP_V2_ROOT if cgroup_v2_root is None else Path(cgroup_v2_root),
            _CGROUP_V1_MEM_ROOT if cgroup_v1_mem_root is None else Path(cgroup_v1_mem_root),
        ))
    if not candidates and use_sysconf_fallback:
        try:
            avail = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))
            if avail > 0:
                candidates.append(avail)
        except (AttributeError, OSError, ValueError):
            pass
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        candidates.append(int(max_host_ram_bytes))
    raw_env_max = os.environ.get("FITQ_MAX_HOST_RAM_BYTES")
    if raw_env_max is not None and raw_env_max.strip() != "":
        try:
            env_cap = parse_byte_size(raw_env_max.strip())
            if env_cap > 0:
                candidates.append(env_cap)
        except ValueError:
            pass
    return min(candidates) if candidates else fallback


def resolve_sens_stream_ram_cap_bytes(
    avail_host_ram: int,
    eff_ram_shards: int,
    *,
    extra_per_shard_bytes: int,
    shm_cache_bytes: int,
    default_cap_fn,
    raw_env_cap: str | None = None,
    max_host_ram_bytes: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> int:
    """Resolve per-shard sensitivity stream RAM cap honoring ``FITQ_SENS_STREAM_RAM_CAP_BYTES`` and ``--max-host-ram``."""
    eff_avail = int(avail_host_ram)
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
        eff_avail = min(eff_avail, int(max_host_ram_bytes)) if eff_avail > 0 else int(max_host_ram_bytes)
    if raw_env_cap is not None and raw_env_cap.strip() != "":
        try:
            env_cap = max(0, int(raw_env_cap.strip()))
        except ValueError as e:
            raise error_cls(
                f"invalid FITQ_SENS_STREAM_RAM_CAP_BYTES={raw_env_cap!r}: expected non-negative integer bytes"
            ) from e
        if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0:
            per_shard_max = max(0, int(max_host_ram_bytes) // max(1, int(eff_ram_shards)))
            return min(env_cap, per_shard_max)
        return env_cap
    return int(default_cap_fn(
        eff_avail, eff_ram_shards, extra_per_shard_bytes=extra_per_shard_bytes, shm_cache_bytes=shm_cache_bytes,
    ))


def host_ram_status_bytes(*, meminfo_path: Path | None = None) -> tuple[int | None, int | None, int | None]:
    """Return ``(used_bytes, total_bytes, avail_bytes)`` for host RAM (respecting cgroup caps)."""
    avail = available_host_ram_bytes(meminfo_path=meminfo_path, fallback=None, use_sysconf_fallback=True)
    total: int | None = None
    mi_p = _PROC_MEMINFO_PATH if meminfo_path is None else Path(meminfo_path)
    try:
        if mi_p.is_file():
            for ln in mi_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemTotal:"):
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        total = int(parts[1]) * 1024
                    break
    except OSError:
        pass
    if total is None:
        try:
            t_sc = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            if t_sc > 0:
                total = t_sc
        except (AttributeError, OSError, ValueError):
            pass
    if total is not None and avail is not None:
        avail = min(avail, total)
        return max(0, total - avail), total, avail
    return None, total, avail


def free_vram_bytes(dev: torch.device | None) -> int:
    """Return free CUDA VRAM in bytes on ``dev`` (0 on CPU or unavailable CUDA)."""
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free_b, _ = _cap_mem_get_info(dev)
        return int(free_b)
    except Exception:
        return 0


def looped_vram_reserve_gib(dev: torch.device) -> float:
    """Conservative VRAM reserve (GiB) for looped-model prefetch caching so FP32 attention softmax cannot OOM."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 18.0
    try:
        _free_vram, total_vram = _cap_mem_get_info(dev)
        total_gib = float(total_vram) / float(1 << 30)
    except Exception:
        return 24.0
    if total_gib >= 48.0:
        return 24.0
    return min(18.0, total_gib * 0.40)


def proportional_vram_reserve_gib(dev: torch.device | None, max_gib: float = 8.0, frac: float = 0.15) -> float:
    """Proportional CUDA VRAM reserve (GiB), capped at ``max_gib`` (scales down on 12-24 GiB GPUs, stays capped on 64-80 GiB)."""
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return float(max_gib)
    try:
        _free_vram, total_vram = _cap_mem_get_info(dev)
        total_gib = float(total_vram) / float(1 << 30)
    except Exception:
        return float(max_gib)
    if total_gib <= 0.0:
        return float(max_gib)
    return min(float(max_gib), total_gib * float(frac))


def vram_budget_bytes(dev: torch.device, reserve_gib: float = 6.0) -> int:
    """Available CUDA VRAM above headroom reserve (0 on CPU or unavailable CUDA)."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        free_vram, total_vram = _cap_mem_get_info(dev)
        cached_free = max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
    except Exception:
        return 0
    eff_reserve = max(reserve_gib, 10.0) if int(total_vram) >= (32 << 30) else reserve_gib
    avail = int(free_vram) + cached_free
    return max(0, avail - int(eff_reserve * (1 << 30)))


def wide_fp64_to_host(
    dev: torch.device | str | None,
    width: int,
    *,
    fp64_matrices: int = 2,
    min_width: int = 8192,
) -> bool:
    """Return True when wide (>= ``min_width``) FP64 buffers should live in host RAM instead of CUDA VRAM.

    Triggers on tight GPUs (<= 20 GiB total VRAM) or whenever free+cached VRAM cannot hold the requested
    FP64 matrices plus one FP32 working product and proportional headroom.
    """
    if dev is None or int(width) < int(min_width):
        return False
    dev_obj = torch.device(dev)
    if dev_obj.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_b, total_b = _cap_mem_get_info(dev_obj)
        cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
    except Exception:
        return False
    if int(total_b) <= 0:
        return False
    if int(total_b) <= (20 << 30):
        return True
    w = int(width)
    need_b = int(fp64_matrices) * w * w * 8 + w * w * 4
    headroom_b = min(4 << 30, max(2 << 30, int(total_b * 0.15)))
    return (int(free_b) + cached_free) < (need_b + headroom_b)


def same_device(a: torch.device, b: torch.device) -> bool:
    """Compare torch devices safely (handles ``torch.device('cuda')`` vs ``torch.device('cuda:0')``)."""
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


_MALLOC_TRIM_UNSET = object()
_MALLOC_TRIM_FN: Any = _MALLOC_TRIM_UNSET


def trim_host_heap() -> bool:
    """Best-effort release of free glibc arena pages back to the OS on Linux (no-op off glibc Linux)."""
    global _MALLOC_TRIM_FN
    fn = _MALLOC_TRIM_FN
    if fn is _MALLOC_TRIM_UNSET:
        if sys.platform == "linux":
            try:
                cand = ctypes.CDLL(None).malloc_trim
                cand.argtypes = [ctypes.c_size_t]
                cand.restype = ctypes.c_int
                fn = cand
            except (OSError, AttributeError):
                fn = None
        else:
            fn = None
        _MALLOC_TRIM_FN = fn
    if fn is None:
        return False
    return bool(fn(0))


def free_cuda_mem(
    dev: torch.device | None = None,
    *,
    min_free_gib: float | None = None,
    collect_gc: bool = True,
) -> None:
    """Release Python cyclic garbage and best-effort free glibc arena pages on Linux (when ``collect_gc=True``),
    plus cached CUDA blocks (optionally only when free VRAM falls below ``min_free_gib``)."""
    if collect_gc:
        gc.collect()
        trim_host_heap()
    if min_free_gib is not None:
        if dev is None or dev.type != "cuda":
            return
        if free_vram_bytes(dev) >= int(min_free_gib * (1 << 30)):
            return
    if torch.cuda.is_available() and (dev is None or dev.type == "cuda"):
        torch.cuda.empty_cache()


def loop_cache_budget_bytes(
    *,
    num_shards: int = 1,
    env_disable: str = "FITQ_EVAL_NO_LOOP_CACHE",
    max_total_gib: float = 12.0,
) -> int:
    """Per-worker host-RAM budget for caching repeated physical layers on looped architectures.

    Divides the aggregate cap (``min(max_total_gib, 25% of available host RAM)``) across
    ``num_shards`` concurrent workers so multi-GPU eval stays well below host/cgroup RAM ceilings.
    """
    if env_disable and os.environ.get(env_disable, "").strip() == "1":
        return 0
    avail = available_host_ram_bytes(fallback=0, use_sysconf_fallback=True) or 0
    if avail <= 0:
        return 0
    cap_bytes = max(0, int(float(max_total_gib) * (1 << 30)))
    total = min(cap_bytes, int(avail * 0.25))
    return total // max(1, int(num_shards))


def module_bytes(mod: nn.Module) -> int:
    """Total unique parameter + buffer bytes owned by ``mod``."""
    seen: set[int] = set()
    total = 0
    for t in list(mod.parameters()) + list(mod.buffers()):
        if id(t) not in seen:
            seen.add(id(t))
            total += int(t.numel()) * int(t.element_size())
    return total


class LayerPrefetcher:
    """Background 1-layer-ahead safetensors prefetcher with optional VRAM-first + bounded-RAM loop cache.

    Falls back directly to ``arch.build_layer(l)`` when ``arch`` has no ``read_layer`` method (unit-test mocks).
    When ``read_threads > 1`` and ``arch.read_pool`` is None, creates and owns ``arch.read_pool`` until ``close()``.
    """

    def __init__(
        self, arch, *, dev: torch.device | None = None, raw_cache_cap_bytes: int = 0,
        priority_layers: set[int] | None = None, vram_reserve_gib: float = 18.0,
        read_threads: int = 0, thread_prefix: str = "fitq-prefetch",
    ):
        self.arch, self.enabled = arch, hasattr(arch, "read_layer")
        self._dev = dev
        self._dev_is_cuda = dev is not None and dev.type == "cuda"
        self._raw_cap = max(0, int(raw_cache_cap_bytes))
        self._vram_reserve_gib = float(vram_reserve_gib)
        self._priority = set(priority_layers or ())
        self._vram_cache: dict[int, dict] = {}
        self._raw_cache: dict[int, dict] = {}
        self._raw_bytes = 0
        self._own_read_pool: ThreadPoolExecutor | None = None
        if self.enabled and read_threads > 1 and getattr(arch, "read_pool", None) is None:
            self._own_read_pool = ThreadPoolExecutor(max_workers=int(read_threads), thread_name_prefix=f"{thread_prefix}-ck")
            arch.read_pool = self._own_read_pool
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_prefix) if self.enabled else None
        self._fut: dict[int, Any] = {}

    @staticmethod
    def _raw_nbytes(raw: dict) -> int:
        return sum(
            int(v.numel()) * int(v.element_size()) if isinstance(v, torch.Tensor)
            else (int(v.nbytes) if hasattr(v, "nbytes") else 0)
            for v in raw.values()
        )

    def _is_cached(self, l: int) -> bool:
        return (l in self._vram_cache) or (l in self._raw_cache)

    def _maybe_cache(self, l: int, raw: dict | None) -> None:
        if raw is None or self._raw_cap <= 0 or self._is_cached(l):
            return
        nb = self._raw_nbytes(raw)
        is_prio = (not self._priority) or (l in self._priority)
        if (is_prio and self._dev_is_cuda and self._dev is not None and nb > 0
                and getattr(self.arch, "offload_experts", "auto") != "always"
                and nb <= vram_budget_bytes(self._dev, reserve_gib=self._vram_reserve_gib)):
            try:
                self._vram_cache[l] = {k: (v.to(self._dev) if isinstance(v, torch.Tensor) else v) for k, v in raw.items()}
                return
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if nb > self._raw_cap:
            return
        if is_prio and self._raw_bytes + nb > self._raw_cap:
            for k in [k for k in list(self._raw_cache) if k not in self._priority]:
                self._raw_bytes = max(0, self._raw_bytes - self._raw_nbytes(self._raw_cache.pop(k)))
                if self._raw_bytes + nb <= self._raw_cap:
                    break
        if self._raw_bytes + nb <= self._raw_cap:
            self._raw_cache[l] = raw
            self._raw_bytes += nb

    def _raw_for_build(self, raw: dict) -> dict:
        return {
            k: (v.clone() if isinstance(v, torch.Tensor) and (self._dev is None or same_device(v.device, self._dev)) else v)
            for k, v in raw.items()
        }

    def prefetch(self, nxt: int | None) -> None:
        if not self.enabled or nxt is None or nxt in self._fut or self._is_cached(nxt):
            return
        assert self._io is not None
        self._fut[nxt] = self._io.submit(self.arch.read_layer, nxt, getattr(self.arch, "read_pool", None))

    def build(self, l: int, nxt: int | None = None):
        if not self.enabled:
            return self.arch.build_layer(l)
        cached = self._vram_cache.get(l)
        if cached is None:
            cached = self._raw_cache.get(l)
        if cached is not None:
            raw = self._raw_for_build(cached)
        else:
            f = self._fut.pop(l, None)
            raw = f.result() if f is not None else (
                self.arch.read_layer(l, getattr(self.arch, "read_pool", None)) if self._raw_cap > 0 else None
            )
            if raw is not None:
                self._maybe_cache(l, raw)
                if l in self._vram_cache:
                    raw = self._raw_for_build(self._vram_cache[l])
                elif l in self._raw_cache:
                    raw = self._raw_for_build(raw)
        for k in list(self._fut):
            if k != nxt:
                self._fut.pop(k).cancel()
        if nxt is not None:
            self.prefetch(nxt)
        return self.arch.build_layer(l, raw)

    def clear_cache(self) -> None:
        self._vram_cache.clear()
        self._raw_cache.clear()
        self._raw_bytes = 0

    def close(self) -> None:
        for f in self._fut.values():
            f.cancel()
        self._fut.clear()
        self.clear_cache()
        if self._io is not None:
            self._io.shutdown(wait=True)
            self._io = None
        if self._own_read_pool is not None:
            self._own_read_pool.shutdown(wait=True)
            if getattr(self.arch, "read_pool", None) is self._own_read_pool:
                self.arch.read_pool = None
            self._own_read_pool = None


@dataclass(frozen=True)
class ArchScheduleInfo:
    """Normalized execution schedule metadata for a decoder architecture."""

    sched: list[tuple[int, int]]
    is_looped: bool
    has_history: bool
    apps_of: dict[int, list[int]]
    last_use: dict[int, int]
    takes_app: bool


def is_looped_arch(arch) -> bool:
    n_layers = int(arch.n_layers)
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(n_layers)])
    return [j for j, _ in sched] != list(range(n_layers))


def has_history_arch(arch) -> bool:
    if not all(callable(getattr(arch, fn, None)) for fn in ("history_refs", "history_pack", "history_out")):
        return False
    if hasattr(arch, "has_history"):
        return bool(arch.has_history)
    return True


def arch_schedule_info(arch, *, n_layers: int | None = None) -> ArchScheduleInfo:
    """Return normalized schedule, looped/history flags, per-layer apps, last-use map, and ``takes_app``."""
    nl = int(arch.n_layers) if n_layers is None else int(n_layers)
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(nl)])
    is_looped = [j for j, _ in sched] != list(range(nl))
    has_history = has_history_arch(arch)
    apps_of: dict[int, list[int]] = {}
    for app_i, (phys_l, _pass_i) in enumerate(sched):
        apps_of.setdefault(int(phys_l), []).append(app_i)
    last_use: dict[int, int] = {}
    if has_history:
        for app_i in range(len(sched)):
            for js in arch.history_refs(app_i).values():
                for j in js:
                    last_use[int(j)] = max(last_use.get(int(j), -1), app_i)
    else:
        for app_i in range(len(sched)):
            last_use[app_i] = app_i
    takes_app = "app" in inspect.signature(arch.run_layer).parameters
    return ArchScheduleInfo(
        sched=sched,
        is_looped=is_looped,
        has_history=has_history,
        apps_of=apps_of,
        last_use=last_use,
        takes_app=takes_app,
    )


def run_app(arch, layer, phys_l: int, x: torch.Tensor, ids: torch.Tensor, app_idx: int, is_looped: bool) -> torch.Tensor:
    """Run one layer application, passing ``app=app_idx`` only for looped schedules."""
    if is_looped:
        return arch.run_layer(layer, phys_l, x, ids, app=app_idx)
    return arch.run_layer(layer, phys_l, x, ids)


def arch_has_ple_cache(arch) -> bool:
    """Return True iff ``arch`` declares host-side PLE/Engram lookup tables via ``st.caps.has_ple``."""
    return bool(getattr(getattr(getattr(arch, "st", None), "caps", None), "has_ple", False))


def ple_ctx(arch, layers: list[int], *ids: torch.Tensor, max_bytes: int | None = None):
    """Return ``arch.ple_cache(layers, *ids[, max_bytes=...])`` context manager when supported, else ``nullcontext()``."""
    if hasattr(arch, "ple_cache"):
        if max_bytes is not None:
            import inspect
            if "max_bytes" in inspect.signature(arch.ple_cache).parameters:
                return arch.ple_cache(layers, *ids, max_bytes=max_bytes)
        return arch.ple_cache(layers, *ids)
    return nullcontext()


def build_ckpt_local_inv(st) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Return ``(inv_local, renames)`` inverted checkpoint-local and rename tables from model settings ``st``."""
    renames = (st.arch.get("checkpoint_renames") or {}) if st is not None else {}
    ckpt_local = (st.arch.get("checkpoint_local") or {}) if st is not None else {}
    inv_local: dict[str, list[str]] = {}
    for mod_name, ck_name in ckpt_local.items():
        inv_local.setdefault(str(ck_name), []).append(str(mod_name))
    return inv_local, renames


def candidate_param_keys(
    short_name: str,
    inv_local: dict[str, list[str]],
    renames: dict[str, str],
) -> list[str]:
    """Generate ordered candidate ``layer.named_parameters()`` keys for checkpoint local name ``short_name``."""
    cands = [f"{short_name}.weight", short_name]
    for mod_name in inv_local.get(short_name, ()):
        cands.extend([f"{mod_name}.weight", mod_name])
    for a, b in renames.items():
        if a in f"{short_name}.weight":
            loc_w = f"{short_name}.weight".replace(a, b)
            cands.append(loc_w)
            if loc_w.endswith(".weight"):
                loc_stem = loc_w[: -len(".weight")]
                cands.append(loc_stem)
                for mod_name in inv_local.get(loc_stem, ()):
                    cands.extend([f"{mod_name}.weight", mod_name])
        if a in short_name:
            loc_r = short_name.replace(a, b)
            cands.extend([f"{loc_r}.weight", loc_r])
            for mod_name in inv_local.get(loc_r, ()):
                cands.extend([f"{mod_name}.weight", mod_name])
    return cands


def resolve_unit_params(
    layer_mod: nn.Module,
    layer_idx: int,
    layer_pfx: str,
    keys: tuple[str, ...] | list[str],
    role: str,
    uid: str,
    st=None,
    *,
    error_cls: type[Exception] = RuntimeError,
) -> list[nn.Parameter]:
    """Find the PyTorch parameter(s) inside ``layer_mod`` belonging to an allocation unit."""
    params = dict(layer_mod.named_parameters())
    inv_local, renames = build_ckpt_local_inv(st)
    xm = st.experts_module if st is not None else "mlp.experts"
    matched: list[nn.Parameter] = []

    if role == "experts":
        kind = "down" if uid.endswith(".down") else "gate_up"
        fused = ((st.arch.get("experts") or {}).get("fused") or {}) if st is not None else {}
        cands = [
            f"{xm}.{kind}_proj",
            f"{xm}.{kind}",
            f"mlp.experts.{kind}_proj",
            f"block_sparse_moe.experts.{kind}_proj",
        ]
        if fused.get(kind):
            cands.append(f"{xm}.{fused[kind]}")
        for cand in cands:
            if cand in params:
                return [params[cand]]
        toks = ("down", "w2") if kind == "down" else ("gate", "up", "w1", "w3")
        for pname, p in params.items():
            if "experts" in pname and pname.endswith(".weight"):
                if any(f".{t}_proj.weight" in pname or f".{t}.weight" in pname for t in toks):
                    matched.append(p)
        if not matched:
            raise error_cls(
                f"layer {layer_idx} unit {uid}: matched 0 expert parameters in {type(layer_mod).__name__} "
                f"(checked {cands}; available expert params: {[k for k in params if 'expert' in k][:6]})"
            )
        return matched

    seen_ids: set[int] = set()
    for k in keys:
        loc = k[len(layer_pfx):] if k.startswith(layer_pfx) else k
        cands = candidate_param_keys(loc, inv_local, renames)
        found = False
        for c in cands:
            if c in params:
                p = params[c]
                if id(p) not in seen_ids:
                    matched.append(p)
                    seen_ids.add(id(p))
                found = True
                break
        if not found:
            raise error_cls(
                f"layer {layer_idx} unit {uid}: key {k!r} (local {loc!r}) matched 0 parameters in "
                f"{type(layer_mod).__name__} (tried {cands[:6]}; available: {sorted(params)[:8]})"
            )
    if not matched:
        raise error_cls(f"layer {layer_idx} unit {uid}: matched 0 parameters for keys {keys}")
    return matched


def extract_experts_inputs(
    args: tuple,
    kwargs: dict,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Extract ``(hidden_states, top_k_index, top_k_weights)`` from an MoE experts module call."""
    x = args[0] if len(args) >= 1 and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
    idx: torch.Tensor | None = None
    wts: torch.Tensor | None = None
    for a in args[1:3]:
        if not isinstance(a, torch.Tensor):
            continue
        if not a.is_floating_point() and idx is None:
            idx = a
        elif a.is_floating_point() and wts is None:
            wts = a
    if idx is None:
        for k in ("top_k_index", "selected_experts", "router_indices"):
            v = kwargs.get(k)
            if isinstance(v, torch.Tensor) and not v.is_floating_point():
                idx = v
                break
    if wts is None:
        for k in ("top_k_weights", "routing_weights", "router_weights"):
            v = kwargs.get(k)
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                wts = v
                break
    return x, idx, wts


def apply_expert_gate(ex_mod: nn.Module, gu: torch.Tensor, inter_dim: int) -> torch.Tensor:
    """Apply an MoE expert module's native gating activation across all supported families."""
    from fitq.convert.families._common import apply_expert_gate as _common_apply_gate

    if not hasattr(ex_mod, "_apply_gate") and not hasattr(ex_mod, "act_fn"):
        g = gu.shape[-1] == 2 * inter_dim
        if g:
            a, b = gu.chunk(2, dim=-1)
            return F.silu(a) * b
        return F.silu(gu)
    return _common_apply_gate(ex_mod, gu, gated=(gu.shape[-1] == 2 * inter_dim))


class RoutingTap:
    """Attach MoE experts/router hooks on a layer to capture per-chunk ``top_k_index`` tensors."""

    def __init__(self, arch, layer_mod: nn.Module):
        self._handles: list = []
        self._ex_captured: list[torch.Tensor] = []
        self._rtr_captured: list[torch.Tensor] = []
        ex_mod = arch.experts(layer_mod) if hasattr(arch, "experts") else None
        rtr_mod = arch.router(layer_mod) if hasattr(arch, "router") else None
        if ex_mod is not None:
            def _pre_ex(_mod, args, kwargs):
                _x, idx, _w = extract_experts_inputs(args, kwargs)
                if idx is not None:
                    self._ex_captured.append(idx.detach().cpu())
            self._handles.append(ex_mod.register_forward_pre_hook(_pre_ex, with_kwargs=True))
        if rtr_mod is not None:
            def _post_rtr(_mod, _inp, out):
                if isinstance(out, tuple):
                    if len(out) >= 3 and isinstance(out[2], torch.Tensor) and not out[2].is_floating_point():
                        self._rtr_captured.append(out[2].detach().cpu())
                    elif len(out) >= 2 and isinstance(out[1], torch.Tensor) and not out[1].is_floating_point():
                        self._rtr_captured.append(out[1].detach().cpu())
            self._handles.append(rtr_mod.register_forward_hook(_post_rtr))

    def reset_chunk(self) -> None:
        self._ex_captured.clear()
        self._rtr_captured.clear()

    def last_indices(self) -> torch.Tensor | None:
        if self._ex_captured:
            return self._ex_captured[-1]
        if self._rtr_captured:
            return self._rtr_captured[-1]
        return None

    def accumulate(
        self,
        route_counts: dict[str, dict[str, list[int]]],
        layer_idx: int,
        domains: list[str],
        n_experts: int,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        top_idx = self.last_indices()
        if top_idx is None:
            return
        b_cur = len(domains)
        if b_cur <= 0:
            return
        l_key = str(layer_idx)
        if valid_mask is not None:
            seq_m = int(valid_mask.shape[1])
            top_idx_3d = top_idx.reshape(b_cur, seq_m, -1)
            for j, dom in enumerate(domains):
                cnts = route_counts.setdefault(dom, {}).setdefault(l_key, [0] * n_experts)
                row_idx = top_idx_3d[j][valid_mask[j].to(dtype=torch.bool, device=top_idx_3d.device)].reshape(-1)
                if row_idx.numel() == 0:
                    continue
                bc = torch.bincount(row_idx.long(), minlength=n_experts)[:n_experts].tolist()
                for e_i, v_i in enumerate(bc):
                    cnts[e_i] += int(v_i)
            return
        top_idx_b = top_idx.reshape(b_cur, -1)
        for j, dom in enumerate(domains):
            cnts = route_counts.setdefault(dom, {}).setdefault(l_key, [0] * n_experts)
            bc = torch.bincount(top_idx_b[j].long(), minlength=n_experts)[:n_experts].tolist()
            for e_i, v_i in enumerate(bc):
                cnts[e_i] += int(v_i)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "RoutingTap":
        return self

    def __exit__(self, *exc) -> None:
        self.remove()


def check_cold_expert_coverage(
    route_counts: dict[str, dict[str, list[int]]] | None,
    *,
    n_layers: int | None = None,
    n_experts: int | None = None,
    low_hit_threshold: int = 16,
    zero_frac_warn: float = 0.05,
    low_frac_warn: float = 0.15,
) -> dict[str, Any] | None:
    """Check finalized MoE ``route_counts`` for dead (0-hit) or cold (<16-hit) experts across all domains."""
    if not route_counts:
        return None
    moe_layers = sorted({str(lk) for dom_map in route_counts.values() if isinstance(dom_map, dict) for lk in dom_map})
    if not moe_layers:
        return None
    eff_e = (
        int(n_experts)
        if (n_experts is not None and int(n_experts) > 0)
        else max(
            (
                len(cnts)
                for dom_map in route_counts.values()
                if isinstance(dom_map, dict)
                for cnts in dom_map.values()
                if isinstance(cnts, list)
            ),
            default=0,
        )
    )
    if eff_e <= 0:
        return None

    total_slots = len(moe_layers) * eff_e
    zero_hit_count = 0
    low_hit_count = 0
    for lk in moe_layers:
        totals_e = [0] * eff_e
        for dom_map in route_counts.values():
            if not isinstance(dom_map, dict):
                continue
            cnts = dom_map.get(lk)
            if isinstance(cnts, list):
                for e_i in range(min(eff_e, len(cnts))):
                    totals_e[e_i] += int(cnts[e_i])
        for c in totals_e:
            if c == 0:
                zero_hit_count += 1
            if c < low_hit_threshold:
                low_hit_count += 1

    zero_frac = zero_hit_count / float(total_slots)
    low_frac = low_hit_count / float(total_slots)
    warned = (zero_frac > zero_frac_warn) or (low_frac > low_frac_warn)
    if warned:
        print(
            f"[fitq auto_sensitivity] WARNING: cold-expert routing coverage detected across {len(moe_layers)} MoE layer(s) "
            f"({total_slots} expert slots): {zero_hit_count}/{total_slots} ({zero_frac * 100:.1f}%) had 0 hits and "
            f"{low_hit_count}/{total_slots} ({low_frac * 100:.1f}%) had < {low_hit_threshold} hits across all domains. "
            f"Supply more calibration rows (--calib-rows / --route-rows) or mix with the bundled default corpus "
            f"for reliable per-expert bit allocation.",
            file=sys.stderr,
            flush=True,
        )
    return {
        "total_slots": total_slots,
        "moe_layers": len(moe_layers),
        "n_experts": eff_e,
        "zero_hit_count": zero_hit_count,
        "low_hit_count": low_hit_count,
        "zero_frac": zero_frac,
        "low_frac": low_frac,
        "warned": warned,
    }
