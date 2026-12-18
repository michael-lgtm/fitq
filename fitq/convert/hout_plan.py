# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Planning, state-machine transitions, disk I/O, width-map filtering, and block merging for ``fitq.convert.hout``."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

from fitq.budget.memory import estimate_hout_segment_from_vram, estimate_hout_segment_terms
from fitq.convert.runner import (
    available_host_ram_bytes,
    has_history_arch as _has_history,
    is_looped_arch as _is_looped,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.streamio import (
    CACHE_SHARE as _STREAMIO_CACHE_SHARE,
    RowReader,
    RowWriter,
    _mem_available as _streamio_mem_available,
)
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save
from fitq.convert.sources import _mask_sha256, file_sha256, ids_sha256, pathfree
from fitq.text.kl_mask import kl_mask_sha256 as _kl_mask_sha256

BUILDER = "fitq.convert.hout"
VERSION = 2                     # 2: no TF32 anywhere (1 summed the dense statistics in TF32)
BLK = 128                       # output block of the routed experts' statistics (= the output rotation's block)
STUB_TAG = b'{"consumed_by": "fitq.convert.hout merge-follow"'

_NON_TWOSIDED_WIDTHS = frozenset({"exact", "8", "6", "plain8", "plain6", "asis"})
_SHARED_INPUT_SUFFIXES = ("gate_proj", "up_proj", ".w1", ".w3", "shared_up_proj")
_SHARED_DOWN_SUFFIXES = ("down_proj", "shared_down_proj", ".w2")


class Budget(Exception):
    """The job's time budget ends: state is saved at the last step boundary; call build() again to resume."""


class HoutPhase(str, Enum):
    """Explicit state-machine phases of the streaming H_out builder."""
    FWD = "fwd"
    HEAD = "head"
    MTP = "mtp"
    BWD = "bwd"
    FINAL = "final"


class HoutError(RuntimeError):
    """Hard error of the output-statistics build (no fallback)."""


def _next_hout_step(
    phase: str | HoutPhase, *, cur_next: int, gpar: int, draw: int, chunk: int, A: int, K: int,
    nchunks: int, mtp: bool, seg_end: int | None = None, seg_start: int | None = None,
    ce_acc: list[float] | None = None, ce_mtp_acc: list[float] | None = None,
    min_bwd_layer: int = 0,
) -> dict:
    """Pure state-machine transition for the streaming H_out builder."""
    ph = HoutPhase(phase)
    if ph == HoutPhase.FWD:
        nxt = seg_end if seg_end is not None else (cur_next + 1)
        return {"next": nxt} if nxt < A else {"phase": HoutPhase.HEAD.value, "next": A}
    if ph == HoutPhase.HEAD:
        return {"phase": HoutPhase.MTP.value} if mtp else {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.MTP:
        return {"phase": HoutPhase.BWD.value, "next": A - 1, "gpar": 0}
    if ph == HoutPhase.BWD:
        floor_idx = seg_start if seg_start is not None else cur_next
        if floor_idx > max(0, int(min_bwd_layer)):
            return {"next": floor_idx - 1, "gpar": 1 - gpar}
        if draw + 1 < K:
            return {"phase": HoutPhase.HEAD.value, "next": A, "draw": draw + 1}
        if chunk == nchunks - 1:
            return {"phase": HoutPhase.FINAL.value, "next": -1}
        return {"phase": HoutPhase.FWD.value, "next": 0, "gpar": 0, "draw": 0, "chunk": chunk + 1,
                "ce_acc0": list(ce_acc or []), "ce_mtp_acc0": list(ce_mtp_acc or [])}
    raise HoutError(f"_next_hout_step: cannot advance from terminal phase {ph.value!r}")


def _atomic_json(p: Path, obj) -> None:
    atomic_write_json(p, obj, indent=1)


def _finite(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


class _FiniteRows:
    """Deferred per-row finiteness check (checked once at step end)."""

    def __init__(self, msg: str):
        self.msg, self.rows, self.flags = msg, [], []

    def add(self, i: int, t: torch.Tensor) -> None:
        self.rows.append(i)
        self.flags.append(torch.isfinite(t).all())

    def check(self) -> None:
        if self.flags:
            bad = [i for i, f in zip(self.rows, torch.stack(self.flags).cpu().tolist()) if not f]
            if bad:
                raise HoutError(self.msg.format(i=bad[0]))
        self.rows, self.flags = [], []


def _sig_diff(a: dict, b: dict) -> str:
    return "; ".join(f"{k}: {a.get(k)!r} vs {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k))


class _Rows:
    """File-backed [N, S, D] array via ``streamio.RowReader`` / ``RowWriter``."""

    _INT = {2: (np.int16, torch.int16), 4: (np.int32, torch.int32)}

    def __init__(self, path: Path, shape, dtype: torch.dtype, create: bool, dev=None, *, drop: bool | None = None):
        isz = torch.empty((), dtype=dtype).element_size()
        if isz not in self._INT:
            raise HoutError(f"hidden-state dtype {dtype} is not storable ({isz}-byte)")
        self.shape = tuple(int(s) for s in shape)
        self.dtype, self.path, self.n, self.create = dtype, Path(path), self.shape[0], bool(create)
        nbytes = int(math.prod(self.shape)) * isz
        self.row_bytes = nbytes // self.n
        self.drop = (nbytes > _STREAMIO_CACHE_SHARE * _streamio_mem_available()) if drop is None else bool(drop)
        self._reader: RowReader | None = None
        self._writer: RowWriter | None = None
        if not self.create:
            if not self.path.exists():
                raise HoutError(f"{self.path}: work file missing (work dir altered; delete it and output to restart)")
            if self.path.stat().st_size != nbytes:
                raise HoutError(f"{self.path}: {self.path.stat().st_size} bytes, expected {nbytes}")
            return
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            if os.fstat(fd).st_size != nbytes:
                os.ftruncate(fd, nbytes)
        finally:
            os.close(fd)
        if dev is not None:
            self._writer = RowWriter(self.path, self.shape, self.dtype, bs=1, dev=dev)

    def rows(self, dev):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        rd = RowReader(self.path, self.shape, self.dtype, bs=1, dev=dev, drop=self.drop)
        self._reader = rd
        try:
            for _i0, _i1, x, _h in rd:
                yield x
        finally:
            if self._reader is rd:
                self._reader = None
            rd.close()

    def put(self, i: int, t: torch.Tensor) -> None:
        t = t.detach()
        if self._writer is None:
            self._writer = RowWriter(self.path, self.shape, self.dtype, bs=1, dev=t.device)
        self._writer.put(i, t)

    def close(self) -> None:
        err: BaseException | None = None
        w, self._writer = self._writer, None
        if w is not None:
            try:
                w.close()
            except BaseException as e:
                err = e
        r, self._reader = self._reader, None
        if r is not None:
            r.close()
        if err is not None:
            raise err

    def abort(self) -> None:
        w, self._writer = getattr(self, "_writer", None), None
        r, self._reader = getattr(self, "_reader", None), None
        for fn in ((lambda: w.__exit__(RuntimeError, None, None)) if w is not None else None,
                   r.close if r is not None else None):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.abort()


def _seg_grad_window(arch, n_layers_seg: int, seq_len: int, dev, max_window: int | None = None) -> int:
    """Number of layers in a ``--segment`` backward whose autograd graphs stay live simultaneously (B=1)."""
    m = max(1, int(n_layers_seg))
    if max_window is not None:
        return max(1, min(m, int(max_window)))
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available():
        return m
    try:
        free_vram, _ = _cap_mem_get_info(d)
        cached_free = max(0, int(torch.cuda.memory_reserved(d)) - int(torch.cuda.memory_allocated(d)))
    except Exception:
        return m
    avail = int(free_vram) + cached_free
    item = torch.empty((), dtype=arch.dtype).element_size()
    cw = int(getattr(arch, "W", getattr(arch, "D", 1024)))
    tc = getattr(arch, "tc", None)
    i_dense = int(getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
    i_moe = (int(getattr(tc, "moe_intermediate_size", 0) or 0)
             * max(1, int(getattr(tc, "num_experts_per_tok", 1) or 1))) if tc is not None else 0
    est_per_layer = max(64 << 20, int(seq_len) * (10 * cw + 6 * max(i_dense, i_moe, 4 * cw)) * item)
    return max(1, min(m, min(int(avail * 0.50), max(0, avail - (2 << 30))) // est_per_layer))


def _local_linear_name(name: str) -> str:
    return name[len("layers.0."):] if name.startswith("layers.0.") else name


def _load_width_map_groups(width_map) -> tuple[dict[str, str] | None, str | None]:
    if width_map is None:
        return None, None
    from fitq.convert import widthmap as _wm
    groups, sha = _wm.load(width_map)
    return dict(groups), str(sha)


def _needs_shared_down_hout(st, layer_idx: int, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """True when routed MoE ``down_proj`` may consume shared-expert ``H_out`` (``experts == 'off'``)."""
    if not getattr(st, "moe", False) or experts != "off":
        return False
    if wm_groups is None or layer_idx < 0:
        return True
    pfx = st.layer_prefix(layer_idx)
    xm = st.experts_module
    ex_prefix = f"{pfx}{xm}."
    per_down = [w for k, w in wm_groups.items() if k.startswith(ex_prefix) and k.endswith(".down") and k != f"{ex_prefix}down"]
    if per_down:
        if any(w not in _NON_TWOSIDED_WIDTHS for w in per_down):
            return True
        # Only skip if every routed expert is accounted for or the layer-wide fallback is also non-two-sided.
        base_w = wm_groups.get(f"{ex_prefix}down", wm_groups.get(f"{pfx}{xm}"))
        return base_w not in _NON_TWOSIDED_WIDTHS
    base_w = wm_groups.get(f"{ex_prefix}down", wm_groups.get(f"{pfx}{xm}"))
    return base_w not in _NON_TWOSIDED_WIDTHS


def _keep_dense_linear(arch, layer_idx: int | None, name: str, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """Return True iff dense linear ``name`` on ``layer_idx`` may be rounded two-sided and needs ``H_out``."""
    skip = tuple(getattr(arch, "no_grad_linears", ()))
    if any(name == s or name.endswith("." + s) for s in skip):
        return False
    st = getattr(arch, "st", None)
    if st is None or not hasattr(st, "linear_role"):
        return True
    from fitq.convert.roles import PACKED_ROLES, UnknownRole
    from fitq.convert.settings import SettingsError

    loc = _local_linear_name(name)
    try:
        role = st.linear_role(loc, layer_idx)
    except (UnknownRole, SettingsError):
        return True
    if role not in PACKED_ROLES:
        return False
    if loc in set(getattr(st, "onesided", ()) or ()):
        return False
    if wm_groups is not None and layer_idx is not None and layer_idx >= 0:
        unit = f"{st.layer_prefix(layer_idx)}{st.checkpoint_local(loc)}"
        w = wm_groups.get(unit)
        if w in _NON_TWOSIDED_WIDTHS:
            shared_inputs = set(getattr(st, "shared_expert_inputs", ()) or ())
            if (
                role == "shared"
                and loc not in shared_inputs
                and (loc.endswith(_SHARED_DOWN_SUFFIXES) or not loc.endswith(_SHARED_INPUT_SUFFIXES))
                and _needs_shared_down_hout(st, layer_idx, wm_groups, experts)
            ):
                return True
            return False
    return True


def _layer_needs_dense_hout(arch, layer_idx: int, wm_groups: dict[str, str] | None, experts: str) -> bool:
    """Metadata-only check for whether decoder layer ``layer_idx`` has any dense linear needing ``H_out``."""
    st = getattr(arch, "st", None)
    if st is None or not hasattr(st, "linear_role"):
        return True
    cand = dict(getattr(st, "linear_roles", {}) or {})
    if getattr(st, "by_type", False):
        lt = st.layer_type(layer_idx)
        if lt is not None:
            cand.update((getattr(st, "linear_roles_by_type", {}) or {}).get(lt, {}))
    if not cand:
        return True
    ck = getattr(arch, "ck", None)
    ck_map = getattr(ck, "map", None) if ck is not None else None
    pfx = st.layer_prefix(layer_idx)
    for loc in cand:
        if ck_map is not None:
            if f"{pfx}{st.checkpoint_local(loc)}.weight" not in ck_map:
                continue
        if _keep_dense_linear(arch, layer_idx, loc, wm_groups, experts):
            return True
    return False


def _check_blocks(parts: list, mans: list, ids: torch.Tensor, text: dict, seed: int, labels: int,
                  kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                  row0: int = 0) -> None:
    """the finished blocks tile the rows ``row0..row0+N-1`` of ``ids`` in order, with one model / seed / label rule / file list"""
    N, S = ids.shape
    base_r0 = int(row0)
    r0 = base_r0
    for p, m in zip(parts, mans):
        off = r0 - base_r0
        if m.get("row0", 0) != r0 or m["seq_len"] != S or m["seed"] != seed or m["builder"] != BUILDER \
                or m["version"] != VERSION or pathfree(m["model"]) != pathfree(mans[0]["model"]) \
                or m.get("labels_k", 1) != labels:
            raise HoutError(f"{p}: block starts at row {m.get('row0', 0)} (expected {r0}) or differs in seq_len / seed / "
                            f"builder / model from the first block, or was built with {m.get('labels_k', 1)} label "
                            f"draws ({labels} expected)")
        if m["rows_sha256"] != ids_sha256(ids[off:off + m["rows"]]):
            raise HoutError(f"{p}: its rows are not rows {r0}..{r0 + m['rows'] - 1} of the text")
        if sorted(m["files"]) != sorted(mans[0]["files"]):
            raise HoutError(f"{p}: other statistics files than the first block")
        if m.get("arith") != mans[0].get("arith"):
            raise HoutError(f"{p}: arithmetic {m.get('arith')!r} differs from the first block's {mans[0].get('arith')!r} "
                            f"(--experts / DeltaNet kernels: every block of a build the same)")
        if m.get("position_weights") != mans[0].get("position_weights"):
            raise HoutError(f"{p}: position weights {m.get('position_weights')!r} differ from the first block's "
                            f"{mans[0].get('position_weights')!r} (every block of a build takes the same weights file)")
        if m.get("width_map_sha256") != mans[0].get("width_map_sha256"):
            raise HoutError(f"{p}: width_map_sha256 {m.get('width_map_sha256')!r} differs from the first block's "
                            f"{mans[0].get('width_map_sha256')!r} (--width-map must match across blocks)")
        if (m.get("kl_mask_sha256") is not None) != (mans[0].get("kl_mask_sha256") is not None):
            raise HoutError(f"{p}: kl_mask_sha256 presence differs from the first block (--kl-mask must match across blocks)")
        if kl_mask is not None and m.get("kl_mask_sha256") is not None:
            if m["kl_mask_sha256"] != _kl_mask_sha256(kl_mask[off:off + m["rows"]]):
                raise HoutError(f"{p}: kl_mask_sha256 does not match rows {r0}..{r0 + m['rows'] - 1} of kl_mask")
        if valid_mask is not None:
            sub_vm = valid_mask[off:off + m["rows"]]
            want_vm_sha = None if bool(sub_vm.all().item()) else _mask_sha256(sub_vm)
            if m.get("valid_mask_sha256") != want_vm_sha:
                raise HoutError(f"{p}: valid_mask_sha256 does not match rows {r0}..{r0 + m['rows'] - 1} of valid_mask")
        r0 += m["rows"]
    if r0 != base_r0 + N:
        raise HoutError(f"blocks cover rows {base_r0}..{r0 - 1}, expected {base_r0}..{base_r0 + N - 1}")
    total_rows = text.get("rows")
    if base_r0 == 0 and (total_rows is None or total_rows == N):
        if total_rows != N or text.get("base_ids_sha256", ids_sha256(ids)) != ids_sha256(ids):
            raise HoutError(f"text dict {text!r} does not describe the {N} rows passed in")
    elif total_rows is not None and base_r0 + N > int(total_rows):
        raise HoutError(f"partial merge slice {base_r0}:{base_r0 + N} exceeds text rows {total_rows}")


def _load_verified_torch(fp: Path, expected_sha: str) -> dict:
    """Stream-verify SHA-256 and rewind a single open file handle (no double-buffer or rename race), then load."""
    with open(fp, "rb") as fh:
        h = hashlib.sha256()
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
        if h.hexdigest() != expected_sha:
            raise HoutError(f"{fp}: sha256 differs from its manifest")
        fh.seek(0)
        return torch.load(fh, map_location="cpu")


def _aliased_storage_ptrs(acc: dict) -> set[int]:
    """Return data pointers shared by more than one tensor in ``acc`` so in-place adds skip aliased entries."""
    seen: set[int] = set()
    dup: set[int] = set()
    tensors = list(acc["dense"].values())
    if "experts" in acc:
        tensors.extend(acc["experts"][k] for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"))
    for t in tensors:
        if isinstance(t, torch.Tensor):
            ptr = t.data_ptr()
            if ptr in seen:
                dup.add(ptr)
            else:
                seen.add(ptr)
    return dup


def _sum_file(n: str, parts: list, shas: list) -> dict:
    acc = None
    aliased: set[int] = set()
    for p, sha in zip(parts, shas):
        d = _load_verified_torch(Path(p) / n, sha)
        if acc is None:
            acc = d
            aliased = _aliased_storage_ptrs(acc)
            continue
        for k in list(d["dense"]):
            v = d["dense"].pop(k)
            cur = acc["dense"][k]
            if cur.dtype == v.dtype and cur.data_ptr() not in aliased:
                cur.add_(v)
            else:
                acc["dense"][k] = cur + v
            del cur, v
        if "experts" in d:
            ea, eb = acc["experts"], d["experts"]
            for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
                v = eb.pop(k)
                cur = ea[k]
                if cur.dtype == v.dtype and cur.data_ptr() not in aliased:
                    cur.add_(v)
                else:
                    ea[k] = cur + v
                del cur, v
            ea["ntok"] += eb["ntok"]
    return acc


def _merge_one(job: tuple) -> tuple:
    out, n, parts, shas, threads = job
    torch.set_num_threads(threads)
    return n, atomic_hash_torch_save(_sum_file(n, parts, shas), Path(out) / n)


def _merge_files(out: Path, jobs: list, procs: int, done) -> None:
    if procs <= 1 or len(jobs) <= 1:
        for n, parts, shas in jobs:
            done(n, atomic_hash_torch_save(_sum_file(n, parts, shas), out / n))
        return
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    threads = max(1, torch.get_num_threads() // procs)
    with ProcessPoolExecutor(min(procs, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_merge_one, (str(out), n, [str(p) for p in parts], list(shas), threads))
                for n, parts, shas in jobs]
        try:
            for f in as_completed(futs):
                done(*f.result())
        except BaseException:
            for f in futs:
                f.cancel()
            raise


def _merge_seconds(mans: list[dict]):
    """Aggregate manifest ``seconds`` across blocks (handles both real dict-of-lists and scalar float)."""
    vals = [m.get("seconds") for m in mans if m.get("seconds") is not None]
    if not vals:
        return 0.0
    if all(isinstance(v, dict) for v in vals):
        keys = dict.fromkeys(k for v in vals for k in v)
        out_sec: dict[str, list] = {}
        for k in keys:
            merged_list: list = []
            for v in vals:
                if k not in v:
                    continue
                if not isinstance(v[k], list):
                    raise HoutError(f"hout merge: manifest seconds[{k!r}] must be a list, got {type(v[k]).__name__}")
                merged_list.extend(v[k])
            out_sec[k] = merged_list
        return out_sec
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return round(sum(float(v) for v in vals), 2)
    raise HoutError(f"hout merge: inconsistent manifest seconds types: {[type(v).__name__ for v in vals]}")


def _merged_manifest(out: Path, mans: list, files: dict, ids: torch.Tensor, text: dict, seed: int, labels: int,
                     kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                     row0: int = 0) -> None:
    N, S = ids.shape
    sig = {k: mans[0]["signature"][k] for k in ("builder", "version", "model", "seq_len", "seed")}
    sig.update(text=dict(text), rows=N, rows_sha256=ids_sha256(ids))
    man = dict(builder=BUILDER, version=VERSION, model=mans[0]["model"], text=dict(text), rows=N, seq_len=S, seed=seed,
               rows_sha256=ids_sha256(ids), files=files, row0=int(row0),
               commit=mans[0].get("commit", ""),
               seconds=_merge_seconds(mans),
               blocks=[{"row0": m.get("row0", 0), "rows": m["rows"], "files": m["files"],
                        "commit": m.get("commit", ""), "seconds": m.get("seconds", 0.0)} for m in mans],
               labels=mans[0]["labels"], arithmetic=mans[0]["arithmetic"] + "; blocks summed in order (merge)",
               code_sha256=mans[0]["code_sha256"], signature=sig)
    if labels > 1:
        sig["labels_k"] = man["labels_k"] = labels
    for opt in ("position_weights", "arith", "width_map_sha256"):
        val = mans[0].get(opt)
        if (val is not None) if opt in ("position_weights", "width_map_sha256") else bool(val):
            sig[opt] = man[opt] = val
    if mans[0].get("kl_mask_sha256") is not None:
        sig["kl_mask_sha256"] = man["kl_mask_sha256"] = (
            _kl_mask_sha256(kl_mask)
            if kl_mask is not None
            else hashlib.sha256(":".join(m["kl_mask_sha256"] for m in mans).encode()).hexdigest()
        )
    if valid_mask is not None and not bool(valid_mask.all().item()):
        sig["valid_mask_sha256"] = man["valid_mask_sha256"] = _mask_sha256(valid_mask)
    elif any(m.get("valid_mask_sha256") is not None for m in mans):
        sig["valid_mask_sha256"] = man["valid_mask_sha256"] = hashlib.sha256(
            ":".join(str(m.get("valid_mask_sha256") or "") for m in mans).encode()
        ).hexdigest()
    _atomic_json(out / "manifest.json", man)


def merge(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print, labels: int = 1,
          procs: int = 1, kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
          row0: int = 0) -> Path:
    """Sum K finished row-block builds into ``out_dir`` in block order."""
    out = Path(out_dir)
    ids = ids.cpu().contiguous()
    mans = []
    for p in parts:
        mp = Path(p) / "manifest.json"
        if not mp.exists():
            raise HoutError(f"{p}: not a finished statistics build (no manifest.json)")
        mans.append(json.loads(mp.read_text()))
    _check_blocks(parts, mans, ids, text, seed, labels, kl_mask=kl_mask, valid_mask=valid_mask, row0=row0)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    _merge_files(out, [(n, parts, [m["files"][n] for m in mans]) for n in sorted(mans[0]["files"])], procs,
                 lambda n, sha: files.__setitem__(n, sha))
    _merged_manifest(out, mans, {n: files[n] for n in sorted(files)}, ids, text, seed, labels,
                     kl_mask=kl_mask, valid_mask=valid_mask, row0=row0)
    log(f"hout: merged {len(parts)} row blocks ({ids.shape[0]} rows) -> {out}")
    return out


def _block_files(p: Path, work: Path) -> dict:
    for f, key in ((p / "manifest.json", None), (work / "state.json", "files")):
        if f.exists():
            try:
                d = json.loads(f.read_text())
            except json.JSONDecodeError:
                return {}
            return dict(d["files"]) if key is None else dict(d.get(key, {}))
    return {}


def _is_stub(fp: Path) -> bool:
    if not fp.exists() or fp.stat().st_size > 4096:
        return False
    with open(fp, "rb") as f:
        return f.read(len(STUB_TAG)) == STUB_TAG


def merge_follow(parts: list, out_dir, ids: torch.Tensor, text: dict, seed: int = 0, log=print, labels: int = 1,
                 works: list | None = None, consume: bool = False, poll_sec: float = 60.0,
                 budget_min: float | None = None, stop_file=None, procs: int = 1,
                 kl_mask: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
                 row0: int = 0) -> Path:
    """Streaming merge while row blocks are still building (optionally stubbing consumed block files)."""
    out = Path(out_dir)
    parts = [Path(p) for p in parts]
    works = [Path(w) for w in works] if works else [p / "work" for p in parts]
    if len(works) != len(parts):
        raise HoutError(f"{len(works)} block work dirs for {len(parts)} blocks")
    ids = ids.cpu().contiguous()
    out.mkdir(parents=True, exist_ok=True)
    fp_ = out / "follow.json"
    fol = json.loads(fp_.read_text()) if fp_.exists() else {"merged": {}, "used": {}}
    t0, verified_now = time.time(), set()

    def stub_done():
        if not consume:
            return
        for n, shas in fol["used"].items():
            for p, sha in zip(parts, shas):
                f = p / n
                if f.exists() and not _is_stub(f):
                    if (f, sha) not in verified_now and file_sha256(f) != sha:
                        raise HoutError(f"{f}: changed after it was merged (sha256 differs from follow.json)")
                    tmp = f.with_name(f.name + ".stub.tmp")
                    tmp.write_bytes(STUB_TAG + b', "sha256": "' + sha.encode() + b'", "merged_into": "'
                                    + str(out.name).encode() + b'"}')
                    os.replace(tmp, f)

    def _check_live_slices() -> list | None:
        mans = [json.loads((p / "manifest.json").read_text()) if (p / "manifest.json").exists() else None
                for p in parts]
        if all(m is not None for m in mans):
            _check_blocks(parts, mans, ids, text, seed, labels, kl_mask=kl_mask, valid_mask=valid_mask, row0=row0)
            return mans
        spans: list[tuple[Path, int, int]] = []
        for p, w, m in zip(parts, works, mans):
            if m is not None:
                spans.append((p, int(m.get("row0", 0)), int(m["rows"])))
            elif (w / "state.json").exists():
                try:
                    sig_w = json.loads((w / "state.json").read_text()).get("sig") or {}
                except (OSError, json.JSONDecodeError):
                    return None
                if "rows" not in sig_w:
                    return None
                spans.append((p, int(sig_w.get("row0", 0)), int(sig_w["rows"])))
            else:
                return None
        cur = int(row0)
        for p, r0_p, rows_p in spans:
            if rows_p < 1 or r0_p != cur:
                raise HoutError(f"{p}: live slice row0={r0_p} rows={rows_p} does not follow row {cur} (overlap or gap)")
            cur += rows_p
        if cur != int(row0) + int(ids.shape[0]):
            raise HoutError(f"live slices cover {cur - int(row0)} rows from {row0}, expected {ids.shape[0]}")
        return None

    mans = _check_live_slices()
    stub_done()
    while True:
        if mans is None:
            mans = _check_live_slices()
        have = [dict(m["files"]) for m in mans] if mans is not None else [_block_files(p, w) for p, w in zip(parts, works)]
        ready = sorted(set.intersection(*[set(h) for h in have]) - set(fol["merged"]), reverse=True) if have else []
        shas_of = {n: [h[n] for h in have] for n in ready}

        def landed(n, sha):
            fol["merged"][n], fol["used"][n] = sha, shas_of[n]
            for p, psha in zip(parts, shas_of[n]):
                verified_now.add((p / n, psha))
            _atomic_json(fp_, fol)
            stub_done()
            log(f"hout follow: {n} merged from {len(parts)} blocks")

        _merge_files(out, [(n, parts, shas_of[n]) for n in ready], procs, landed)
        if mans is None:
            mans = _check_live_slices()
        if mans is not None:
            if set(mans[0]["files"]) - set(fol["merged"]):
                continue
            for n in mans[0]["files"]:
                if fol["used"][n] != [m["files"][n] for m in mans]:
                    raise HoutError(f"{n}: merged from block files whose sha256 differ from the blocks' manifests")
            _merged_manifest(out, mans, {n: fol["merged"][n] for n in sorted(mans[0]["files"])}, ids, text, seed, labels,
                             kl_mask=kl_mask, valid_mask=valid_mask, row0=row0)
            log(f"hout follow: merged {len(parts)} row blocks ({ids.shape[0]} rows) -> {out}")
            return out
        if stop_file is not None and Path(stop_file).exists():
            log(f"hout follow: stop file {stop_file}: {len(fol['merged'])} files merged so far")
            return None
        if budget_min is not None and (time.time() - t0) / 60 + poll_sec / 60 > budget_min:
            raise Budget(f"hout follow: budget reached, {len(fol['merged'])} files merged so far")
        time.sleep(poll_sec)


def text_rows(text_dir, legacy, model_dir, rows: int | None, sampletext_root, row_len: int | None = None
              ) -> tuple[torch.Tensor, dict]:
    from fitq.convert.sources import load_text
    ids, text = load_text(None if text_dir is None else str(text_dir), None if legacy is None else str(legacy),
                          str(model_dir), None if sampletext_root is None else Path(sampletext_root), row_len=row_len)
    n = ids.shape[0] if rows is None else rows
    if not 1 <= n <= ids.shape[0]:
        raise HoutError(f"{text_dir or legacy}: --rows {n}, the text has {ids.shape[0]} rows")
    base = ids[:n].contiguous()
    return base, {"text_id": text.get("text_id"), "ids_sha256": text["ids_sha256"], "rows": n,
                  "base_ids_sha256": ids_sha256(base)}


def _mem_available() -> int | None:
    return available_host_ram_bytes(fallback=None)


def _resolve_chunk_dir(a) -> Path | None:
    if a.chunk_dir is not None:
        return Path(a.chunk_dir)
    if Path("/dev/shm").is_dir():
        from fitq.convert.runtime.ux import make_fitq_shm_dir

        wk = Path(a.work) if a.work is not None else Path(a.out) / "work"
        tag = hashlib.sha256(str(wk.resolve()).encode()).hexdigest()[:12]
        return make_fitq_shm_dir("hout", tag)
    return None


def segment_plan(a, arch, chunk_rows: int | None, n_rows: int, log=print) -> int:
    """Resolve ``--segment`` (positive int or ``'auto'`` via ``estimate_hout_segment_from_vram``)."""
    raw = str(getattr(a, "segment", "1"))
    if raw != "auto":
        try:
            seg = int(raw)
        except ValueError:
            raise HoutError(f"--segment {raw!r}: expected an integer >= 1 or 'auto'") from None
        if seg < 1:
            raise HoutError(f"--segment {seg}: must be >= 1")
        return seg
    for cond, reason in (
        (chunk_rows is not None and chunk_rows < n_rows, "row-chunking is active"),
        (_is_looped(arch) or _has_history(arch), "looped / history-carried architecture"),
        (getattr(arch, "offload_experts", "auto") == "always", "--offload-experts always"),
        (torch.device(arch.dev).type != "cuda" or not torch.cuda.is_available(), "non-CUDA device"),
    ):
        if cond:
            log(f"hout: --segment auto -> 1 ({reason})")
            return 1
    free_bytes, _ = _cap_mem_get_info(torch.device(arch.dev))
    layer_bytes, hout_acc_bytes, max_gram_dim = estimate_hout_segment_terms(
        arch, blk=BLK, experts=str(getattr(a, "experts", "off")),
    )
    seg = estimate_hout_segment_from_vram(
        int(arch.n_layers), int(free_bytes), layer_bytes,
        hout_acc_bytes=hout_acc_bytes, max_gram_dim=max_gram_dim,
    )
    per_layer_est = max(1, int(layer_bytes * 2.5), int(layer_bytes * 1.25) + int(hout_acc_bytes * 1.10))
    peak_scratch = 2 * max_gram_dim * max_gram_dim * 4
    log(f"hout: --segment auto -> {seg} layers (free VRAM {free_bytes / 2 ** 30:.1f} GiB, "
        f"est {per_layer_est / 2 ** 30:.2f} GiB/layer [weights {layer_bytes / 2 ** 30:.2f} + "
        f"H_out {hout_acc_bytes / 2 ** 30:.2f}], peak Gram scratch {peak_scratch / 2 ** 30:.2f} GiB)")
    return seg


def _auto_chunk_budget_bytes(avail: int, mem_div: int, chunk_dir) -> int:
    """Headroom-aware host-RAM budget for automatic H_out row chunking.

    Preserves the conservative ``25%`` cap on small (<= 32 GiB) hosts while letting large-RAM
    machines use up to ``min(55% of available, available - 24 GiB)`` instead of spilling to NVMe.
    Still capped by 75% of free ``/dev/shm`` when ``chunk_dir is None``.
    """
    div = max(1, int(mem_div))
    raw_cap = max(avail // 4, min(int(avail * 0.55), avail - (24 << 30)))
    budget = raw_cap // div
    if chunk_dir is None and Path("/dev/shm").is_dir():
        try:
            budget = min(budget, ((shutil.disk_usage("/dev/shm").free * 3) // 4) // div)
        except OSError:
            pass
    return budget


def chunk_plan(
    a, arch, n_rows: int, seq_len: int, log=print, *,
    mem_available_fn=None, segment_plan_fn=None,
) -> tuple[int | None, Path | None]:
    """Resolve ``(--row-chunk, --chunk-mem-gib, --chunk-dir)`` -> ``(rows_per_chunk, chunk_dir)``."""
    mem_fn = _mem_available if mem_available_fn is None else mem_available_fn
    seg_fn = segment_plan if segment_plan_fn is None else segment_plan_fn
    if a.row_chunk == "off":
        return None, None
    seg_raw = str(getattr(a, "segment", "1"))
    item = torch.empty((), dtype=arch.dtype).element_size()
    if a.row_chunk == "auto":
        if _is_looped(arch):
            log("hout: looped model architecture: --row-chunk auto falling back to one pass (off)")
            return None, None
        if seg_raw != "auto":
            try:
                if int(seg_raw) > 1:
                    log(f"hout: --segment {seg_raw} requested: --row-chunk auto falling back to one pass (off)")
                    return None, None
            except ValueError:
                pass
        else:
            est_seg = seg_fn(a, arch, None, n_rows, log=lambda _m: None)
            if est_seg > 1:
                n_segs = (int(arch.n_layers) + est_seg - 1) // est_seg
                per_row_seg = (n_segs + 3) * arch.W * seq_len * item
                avail = mem_fn()
                mem_div = max(1, int(getattr(a, "mem_divisor", 1) or 1))
                budget: float | int | None
                if a.chunk_mem_gib is not None:
                    budget = (a.chunk_mem_gib * 2 ** 30) / mem_div
                elif avail:
                    budget = _auto_chunk_budget_bytes(int(avail), mem_div, a.chunk_dir)
                else:
                    budget = None
                if budget is not None and n_rows * per_row_seg <= budget:
                    cdir = _resolve_chunk_dir(a)
                    log(f"hout: --segment auto resolves to {est_seg} layers: single pass of {n_rows} rows, "
                        f"{n_rows * per_row_seg / 2 ** 30:.1f} GiB of boundary files in {cdir or 'the work dir'}")
                    return n_rows, cdir
                if a.chunk_mem_gib is None:
                    log(f"hout: --segment auto resolves to {est_seg} layers: --row-chunk auto falling back to one pass (off)")
                    return None, None
    per_row = ((arch.n_layers * arch.D + 2 * arch.W) if _has_history(arch) else ((arch.n_layers + 3) * arch.W)) * seq_len * item
    if a.row_chunk == "auto":
        avail = mem_fn()
        mem_div = max(1, int(getattr(a, "mem_divisor", 1) or 1))
        if a.chunk_mem_gib is not None:
            budget = (a.chunk_mem_gib * 2 ** 30) / mem_div
        elif avail:
            budget = _auto_chunk_budget_bytes(int(avail), mem_div, a.chunk_dir)
        else:
            log("hout: no memory figure (no /proc/meminfo, no --chunk-mem-gib): one pass, work files in --work")
            return None, None
        rows = int(budget // per_row)
        if rows < 1:
            if a.chunk_mem_gib is None:
                log(f"hout: available chunk budget {budget / 2 ** 30:.2f} GiB holds < 1 row "
                    f"({per_row / 2 ** 30:.2f} GiB/row): falling back to one pass, work files in --work")
                return None, None
            raise HoutError(f"--chunk-mem-gib {a.chunk_mem_gib:.2f} GiB holds no row ({per_row / 2 ** 30:.2f} GiB/row); "
                            f"give --row-chunk off or more memory")
    else:
        rows = int(a.row_chunk)
        if rows < 1:
            raise HoutError(f"--row-chunk {a.row_chunk}: a number >= 1, 'auto' or 'off'")
    rows = min(rows, n_rows)
    cdir = _resolve_chunk_dir(a)
    log(f"hout: row chunks of {rows} of {n_rows} rows ({-(-n_rows // rows)} chunks), {rows * per_row / 2 ** 30:.1f} GiB "
        f"of work files per chunk in {cdir or 'the work dir'}")
    return rows, cdir
