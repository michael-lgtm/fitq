# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Output-side Fisher statistics builder (``fitq.convert.hout``, layer-streamed).

Computes sampled-label Fisher statistics ``H_out = sum_t d_t d_t^T`` for every decoder linear
(and optional routed experts / MTP block) one layer or segment at a time:
  1. Forward pass across layers/applications storing boundary hidden states on disk.
  2. Head (and optional MTP) sampled-label gradient generation (``seed * 1000003 + r``).
  3. Backward pass recomputing each layer with autograd and accumulating dense/expert H_out.
Supports multi-draw averaging (``--hout-labels K``), row chunking (``--row-chunk``),
multi-layer segments (``--segment``), looped/history-carried schedules, CPU expert offload,
and parallel row-slice sharding + streaming ``--merge --follow``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fitq.convert.expert_upload import expert_to_device
from fitq.convert.hout_plan import (
    BLK,
    BUILDER,
    STUB_TAG,
    VERSION,
    Budget,
    HoutError,
    HoutPhase,
    _NON_TWOSIDED_WIDTHS,
    _SHARED_DOWN_SUFFIXES,
    _SHARED_INPUT_SUFFIXES,
    _FiniteRows,
    _Rows,
    _atomic_json,
    _block_files,
    _check_blocks,
    _finite,
    _is_stub,
    _keep_dense_linear,
    _layer_needs_dense_hout,
    _load_verified_torch,
    _load_width_map_groups,
    _local_linear_name,
    _mem_available,
    _merge_files,
    _merge_one,
    _merged_manifest,
    _needs_shared_down_hout,
    _next_hout_step,
    _resolve_chunk_dir,
    _seg_grad_window,
    _sig_diff,
    _sum_file,
    chunk_plan as _hout_plan_chunk_plan,
    merge,
    merge_follow,
    segment_plan,
    text_rows,
)
from fitq.convert.runner import (
    LayerPrefetcher,
    available_host_ram_bytes,
    free_cuda_mem,
    has_history_arch as _has_history,
    is_looped_arch as _is_looped,
)
from fitq.convert.sources import _mask_sha256, file_sha256, ids_sha256, load_valid_mask, pathfree
from fitq.convert.runtime.subprocess_orch import atomic_hash_torch_save
from fitq.convert.runtime.version import version
from fitq.text.kl_mask import (
    kl_mask_sha256 as _kl_mask_sha256,
    kl_mask_to_hout_scale as _kl_mask_to_hout_scale,
    load_or_infer_kl_mask as _load_or_infer_kl_mask,
)

MTP_SEED_ADD = 500000007        # the MTP block's own labels: generator seed * SEED_MUL + r + MTP_SEED_ADD
LABEL_DRAW_ADD = 2147483647     # label draw k (prime 2^31 - 1): generator seed ... + k * LABEL_DRAW_ADD (k = 0: 1 draw)
EXPERT_PEND = 32768             # tokens per expert-statistics call (hout_moe.py's grouping)
SEED_MUL = 1000003              # label generator of row r: seed * SEED_MUL + r (hout.py)
GRAD_BLOCK = 4096               # tokens per softmax / multinomial block of the sampled-label gradient (see sampled_grad)
PKG = Path(__file__).resolve().parent
DATA_KEYS = ("builder", "version", "model", "text", "rows", "seq_len", "seed", "rows_sha256",
             "labels_k",         # what a result is of (labels_k: only K > 1 records it; absent = one draw)
             "position_weights",   # --position-weights (fitq.convert.posw): recorded only when given; absent = unweighted
             "kl_mask_sha256",     # assistant-only Fisher mask (--kl-mask auto): recorded only when active; absent = unmasked
             "valid_mask_sha256",  # right-padded single-doc valid-token mask: recorded only when active; absent = all valid
             "width_map_sha256",   # --width-map: recorded only when given; absent = no width-map dense linear skipping
             "arith")              # arith_record(): --experts grouped / fast DeltaNet kernels; absent = today's arithmetic
EXPERT_SUMS = ("Rg", "Ru", "Rd", "Ad")   # label-dependent expert sums (averaged over draws); gsum / n / ntok are not
CODE_FILES = ("hout.py", "arch.py", "ckpt.py")   # + the model's code-path file (code_sha256)
_clock = time.time              # one clock for budgets and step times (tests replace it)


def code_sha256(st) -> dict:
    import importlib.util
    from fitq.convert.families.registry import CODE_PATHS
    out = {}
    for f in dict.fromkeys(CODE_FILES + (st.code_file,)):
        p = PKG / f
        if not p.exists():
            p_fam = PKG / "families" / f
            if p_fam.exists():
                p = p_fam
            else:
                cp = st.arch.get("code_path")
                mod_name = CODE_PATHS.get(cp, (None, None))[0] if cp else None
                spec = importlib.util.find_spec(mod_name) if mod_name else None
                if spec is not None and spec.origin:
                    p = Path(spec.origin)
        out[f] = file_sha256(p)
    return out


def converter_commit() -> str:
    v = version()
    return v["commit"] + ("+dirty" if v["dirty"] else "")


SUM_MODES = ("ieee", "bf16", "split")


def _tc_ok(*ts: torch.Tensor) -> bool:
    return all(t.is_cuda for t in ts)


def _hilo(X: torch.Tensor, sums: str):
    if X.dtype == torch.bfloat16:
        return X, None
    hi = X.to(torch.bfloat16)
    return (hi, None) if sums == "bf16" else (hi, (X.float() - hi.float()).to(torch.bfloat16))


def _gram_add(acc: torch.Tensor, X: torch.Tensor, sums: str) -> None:
    """``acc [m, m] fp32 += X^T X`` for ``X [T, m]`` under ``sums`` (``ieee`` | ``bf16`` | ``split``)."""
    if sums == "ieee" or not _tc_ok(X):
        Xf = X.float()
        if Xf.is_cuda:
            from fitq.convert.syrk import _use_triton_for, syrk_mode, triton_syrk
            if _use_triton_for(Xf, syrk_mode()):
                acc += triton_syrk(Xf, layout="sym")
                return
        acc.addmm_(Xf.T, Xf)
        return
    hi, lo = _hilo(X, sums)
    from fitq.convert.runtime.compat import mm_f32
    from fitq.convert.syrk import syrk_gram
    acc += syrk_gram(hi, psd_tol=None)
    if lo is not None:
        c = mm_f32(hi.T, lo)
        acc += c
        acc += c.T


def _blocks(X: torch.Tensor, b: int = BLK, sums: str = "ieee") -> torch.Tensor:
    """Diagonal ``b x b`` blocks of ``X^T X`` for ``X [T, m]`` -> ``[m/b, b, b]`` fp32."""
    T, m = X.shape
    if sums == "ieee" or not _tc_ok(X):
        Xb = X.float().view(T, m // b, b).transpose(0, 1)
        return torch.bmm(Xb.transpose(1, 2), Xb)
    from fitq.convert.runtime.compat import bmm_f32
    hi, lo = _hilo(X, sums)
    hb = hi.reshape(T, m // b, b).transpose(0, 1)
    out = bmm_f32(hb.transpose(1, 2), hb)
    if lo is not None:
        c = bmm_f32(hb.transpose(1, 2), lo.reshape(T, m // b, b).transpose(0, 1))
        out += c
        out += c.transpose(1, 2)
    return out


def _mm32(a: torch.Tensor, b: torch.Tensor, sums: str) -> torch.Tensor:
    if sums == "ieee" or not _tc_ok(a, b):
        return a.float() @ b.float()
    from fitq.convert.runtime.compat import mm_f32
    return mm_f32(a.to(torch.bfloat16), b.to(torch.bfloat16))


def _silu_grad(a: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(a)
    return s * (1 + a * (1 - s))


def _swiglu_limit(arch, ex):
    lim, own = getattr(arch.tc, "swiglu_limit", None), getattr(ex, "swiglu_limit", None)
    if own != lim:
        raise HoutError(f"expert module swiglu_limit {own!r} != text config swiglu_limit {lim!r}")
    if lim is not None and not (isinstance(lim, (int, float)) and not isinstance(lim, bool) and lim > 0):
        raise HoutError(f"swiglu_limit {lim!r}: expected a positive number or None")
    return None if lim is None else float(lim)


# ----------------------------------------------------------------------------------------------------------------------
# routed experts as one grouped computation (--experts grouped)
# ----------------------------------------------------------------------------------------------------------------------
EXPERT_MODES = ("off", "loop", "grouped_seq")


def _gmm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Rows of a sorted by group times b[g] ([G, K, N]) -> [rows, N] via ``F.grouped_mm`` on CUDA BF16."""
    if (a.is_cuda and not getattr(torch.version, "hip", None)
            and a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
            and hasattr(F, "grouped_mm") and a.shape[0] > 0
            and a.shape[-1] % 8 == 0 and b.shape[-1] % 8 == 0):
        return F.grouped_mm(a, b, offs=offs)
    parts, s = [], 0
    for g, e in enumerate(offs.tolist()):
        parts.append(a[s:e] @ b[g])
        s = e
    return torch.cat(parts) if parts else torch.empty((0, b.shape[-1]), dtype=a.dtype, device=a.device)


def _scatter_sum_slots(
    slots: torch.Tensor, order: torch.Tensor, top_k_index: torch.Tensor,
    T: int, K: int, seq: bool, out_dtype: torch.dtype, *, reverse: bool = False,
) -> torch.Tensor:
    """Reduce sorted [T*K, D] expert slots back to [T, D] (fp32 sum or loop-ordered sequential sum)."""
    inv = torch.argsort(order)
    if not seq:
        return slots.index_select(0, inv).view(T, K, -1).sum(1, dtype=torch.float32).to(out_dtype)
    pos = inv.view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
    if reverse:
        out = slots.index_select(0, pos[:, K - 1])
        for j in range(K - 2, -1, -1):
            out = out + slots.index_select(0, pos[:, j])
        return out
    out = torch.zeros(T, slots.shape[-1], dtype=out_dtype, device=slots.device)
    for j in range(K):
        out = out + slots.index_select(0, pos[:, j])
    return out.to(out_dtype)


def _offloaded_grouped_fwd_core(hidden_states, top_k_index, top_k_weights, ex, chunk_size: int, seq: bool):
    """No-grad chunk-streamed grouped forward used by ``_OffloadedGroupedExpertsFn`` and no-grad calls."""
    from fitq.convert.arch import _apply_expert_gate

    T, K = top_k_index.shape
    if T == 0 or top_k_index.numel() == 0:
        return torch.zeros_like(hidden_states), None, None, None
    dev, E = hidden_states.device, int(ex.num_experts)
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    counts_t = torch.bincount(flat, minlength=E)[:E]
    offs_all = [0]
    for c in counts_t.tolist():
        offs_all.append(offs_all[-1] + c)
    tok = order // K
    wts = top_k_weights.reshape(-1).index_select(0, order)
    y_all = torch.empty((T * K, hidden_states.shape[-1]),
                        dtype=torch.promote_types(hidden_states.dtype, top_k_weights.dtype), device=dev)
    with torch.no_grad():
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            s0, s1 = offs_all[c0], offs_all[c1]
            if s0 == s1:
                continue
            gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
            dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
            offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
            h_c = _apply_expert_gate(ex, _gmm(hidden_states.index_select(0, tok[s0:s1]), gu_c.transpose(-2, -1), offs_c))
            y_all[s0:s1] = _gmm(h_c, dn_c.transpose(-2, -1), offs_c) * wts[s0:s1, None]
            del gu_c, dn_c, offs_c, h_c
        out = _scatter_sum_slots(y_all, order, top_k_index, T, K, seq, hidden_states.dtype)
    del y_all
    return out, order, counts_t, offs_all


class _OffloadedGroupedExpertsFn(torch.autograd.Function):
    """Differentiable chunk-streamed ``experts_grouped_forward`` for CPU-offloaded MoE experts."""

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, ex, chunk_size: int, seq: bool):
        out, order, counts_t, offs_all = _offloaded_grouped_fwd_core(
            hidden_states, top_k_index, top_k_weights, ex, chunk_size, seq
        )
        if order is None:
            ctx.empty = True
            return out
        ctx.empty, ctx.ex, ctx.chunk_size, ctx.seq, ctx.offs_all = False, ex, chunk_size, seq, offs_all
        ctx.save_for_backward(hidden_states, top_k_index, top_k_weights, order, counts_t)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        from fitq.convert.arch import _apply_expert_gate

        if ctx.empty:
            return (torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None), None, None, None, None, None
        hidden_states, top_k_index, top_k_weights, order, counts_t = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return None, None, None, None, None, None
        ex, chunk_size, seq, offs_all = ctx.ex, ctx.chunk_size, ctx.seq, ctx.offs_all
        dev, E, (T, K) = hidden_states.device, int(ex.num_experts), top_k_index.shape
        tok = order // K
        wts = top_k_weights.reshape(-1).index_select(0, order)
        grad_y = grad_output.to(torch.promote_types(hidden_states.dtype, top_k_weights.dtype))
        gx_slots = torch.empty((T * K, hidden_states.shape[-1]), dtype=hidden_states.dtype, device=dev) if need_x else None
        gw_slots = torch.empty((T * K,), dtype=top_k_weights.dtype, device=dev) if need_w else None
        for c0 in range(0, E, chunk_size):
            c1 = min(E, c0 + chunk_size)
            s0, s1 = offs_all[c0], offs_all[c1]
            if s0 == s1:
                continue
            gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
            dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
            offs_c = torch.cumsum(counts_t[c0:c1], 0).to(torch.int32)
            x_c = hidden_states.index_select(0, tok[s0:s1]).detach().requires_grad_(need_x)
            w_c = wts[s0:s1].detach().requires_grad_(need_w)
            gy_c = grad_y.index_select(0, tok[s0:s1])
            with torch.enable_grad():
                h_c = _apply_expert_gate(ex, _gmm(x_c, gu_c.transpose(-2, -1), offs_c))
                y_c = _gmm(h_c, dn_c.transpose(-2, -1), offs_c) * w_c[:, None]
                req = [inp for inp, flag in ((x_c, need_x), (w_c, need_w)) if flag]
                grads = torch.autograd.grad(y_c, req, gy_c)
            if need_x:
                gx_slots[s0:s1] = grads[0].to(gx_slots.dtype)
            if need_w:
                gw_slots[s0:s1] = grads[1 if need_x else 0].to(gw_slots.dtype)
            del gu_c, dn_c, offs_c, x_c, w_c, gy_c, h_c, y_c, grads
        grad_x = (_scatter_sum_slots(gx_slots, order, top_k_index, T, K, seq, hidden_states.dtype, reverse=True)
                  if need_x else None)
        grad_w = gw_slots.index_select(0, torch.argsort(order)).view(T, K) if need_w else None
        return grad_x, None, grad_w, None, None, None


def experts_grouped_forward(self, hidden_states, top_k_index, top_k_weights):
    """Routed experts via grouped GEMM (``F.grouped_mm`` on CUDA BF16, offloaded when on CPU)."""
    if (self.gate_up_proj.device != hidden_states.device or self.down_proj.device != hidden_states.device
            or getattr(self, "_offload_experts", False)):
        from fitq.convert.arch import _offload_chunk_size
        seq = getattr(self, "_seq_sum", False)
        chunk_size = _offload_chunk_size(self, int(self.num_experts))
        if torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad):
            return _OffloadedGroupedExpertsFn.apply(hidden_states, top_k_index, top_k_weights, self, chunk_size, seq)
        return _offloaded_grouped_fwd_core(hidden_states, top_k_index, top_k_weights, self, chunk_size, seq)[0]
    T, K = top_k_index.shape
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    offs = torch.cumsum(torch.bincount(flat, minlength=self.num_experts)[: self.num_experts], 0).to(torch.int32)
    seq = getattr(self, "_seq_sum", False)
    if seq:
        pos = torch.argsort(order).view(T, K).gather(1, torch.argsort(top_k_index, dim=1))
        x = _GatherSeq.apply(hidden_states, order // K, pos)
    else:
        x = hidden_states.index_select(0, order // K)
    gu = _gmm(x, self.gate_up_proj.transpose(-2, -1), offs)
    if hasattr(self, "_apply_gate"):
        h = self._apply_gate(gu)
    else:
        g, u = gu.chunk(2, dim=-1)
        h = self.act_fn(g) * u
    y = _gmm(h, self.down_proj.transpose(-2, -1), offs) * top_k_weights.reshape(-1).index_select(0, order)[:, None]
    if not seq:
        return y.index_select(0, torch.argsort(order)).view(T, K, -1).sum(1, dtype=torch.float32).to(hidden_states.dtype)
    out = torch.zeros(T, y.shape[-1], dtype=hidden_states.dtype, device=y.device)
    for j in range(K):
        out = out + y.index_select(0, pos[:, j])
    return out.to(hidden_states.dtype)


class _GatherSeq(torch.autograd.Function):
    """x.index_select(0, src) whose backward sums a token's K slot gradients in model dtype, last expert first."""

    @staticmethod
    def forward(ctx, x, src, pos):
        ctx.save_for_backward(pos)
        return x.index_select(0, src)

    @staticmethod
    def backward(ctx, g):
        (pos,) = ctx.saved_tensors
        K = pos.shape[1]
        gx = g.index_select(0, pos[:, K - 1])
        for j in range(K - 2, -1, -1):
            gx = gx + g.index_select(0, pos[:, j])
        return gx, None, None


def _set_experts(arch, block, mode: str) -> None:
    """Install ``experts_grouped_forward`` for ``grouped_seq`` or CUDA BF16 ``off``; ``loop`` keeps loop order."""
    ex = arch.experts(block)
    if ex is None or getattr(ex, "_custom_forward", False):
        return
    if mode == "grouped_seq":
        ex._seq_sum = True
        ex.forward = experts_grouped_forward.__get__(ex)
    elif mode == "loop":
        ex._force_loop = True
    elif (mode == "off" and torch.device(arch.dev).type == "cuda" and not getattr(torch.version, "hip", None)
          and arch.dtype == torch.bfloat16 and hasattr(F, "grouped_mm")):
        if (hasattr(ex, "gate_up_proj") and hasattr(ex, "down_proj")
                and ex.gate_up_proj.shape[1] % 8 == 0 and ex.gate_up_proj.shape[2] % 8 == 0
                and ex.down_proj.shape[1] % 8 == 0 and ex.down_proj.shape[2] % 8 == 0):
            ex._seq_sum = True
            ex.forward = experts_grouped_forward.__get__(ex)


FAST_KERNELS = (("fla", "fla.ops.gated_delta_rule", "chunk_gated_delta_rule", "flash-linear-attention"),
                ("causal_conv1d", "causal_conv1d", "causal_conv1d_fn", "causal-conv1d"))


def arith_record(experts: str, sums: str = "ieee") -> dict:
    """Record non-default arithmetic flags (experts mode, sums mode, fast DeltaNet kernel versions)."""
    import importlib
    import importlib.metadata
    rec = {}
    if experts != "loop":
        rec["experts"] = experts
    if sums != "ieee":
        rec["sums"] = sums
    for key, mod, fn, dist in FAST_KERNELS:
        try:
            ok = getattr(importlib.import_module(mod), fn, None) is not None
        except Exception:
            ok = False
        if ok:
            try:
                rec[key] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                rec[key] = "unknown version"
    return rec


class _Ieee:
    """Enforce IEEE fp32 (no TF32) throughout the build and restore caller settings on exit."""

    def __init__(self):
        from fitq.convert.runtime.compat import save_fp32_state, set_ieee_fp32
        self.saved = save_fp32_state()
        set_ieee_fp32(set_=True)
        self.check()

    def check(self) -> None:
        from fitq.convert.runtime.compat import set_ieee_fp32
        bad = [f"{n}={v}" for n, v in set_ieee_fp32(set_=False).items() if v != "ieee"]
        if bad:
            raise HoutError(f"fp32 precision changed during the build ({', '.join(bad)}): the statistics are IEEE only")

    def restore(self) -> None:
        from fitq.convert.runtime.compat import restore_fp32_state
        restore_fp32_state(self.saved)


class _ExpertStats:
    """Device accumulators for one MoE layer's block-diagonal routed-expert output statistics."""

    def __init__(self, ex, dev, limit: float | None = None, sums: str = "ieee", gate=None):
        E, I2, D = ex.gate_up_proj.shape
        I = ex.down_proj.shape[2]
        if I % BLK or D % BLK:
            raise HoutError(f"expert widths I={I}, D={D} are not multiples of the {BLK}-row block")
        self.E, self.limit, self.sums, self.gate, self.gated = E, limit, sums, gate, (I2 == 2 * I)
        self.Rg = torch.zeros(E, I // BLK, BLK, BLK, device=dev)
        self.Ru = torch.zeros_like(self.Rg)
        self.Rd = torch.zeros(E, D // BLK, BLK, BLK, device=dev)
        self.Ad = torch.zeros(D // BLK, BLK, BLK, device=dev)
        self.gsum = torch.zeros(E, dtype=torch.float64, device=dev)
        self.n = torch.zeros(E, dtype=torch.long, device=dev)
        self.ntok = 0

    @torch.no_grad()
    def add(self, ex, x, idx, w, dz):
        if hasattr(ex, "post_expert_norm"):
            raise NotImplementedError(
                "two-sided expert output statistics (--moe-experts twosided) are not supported on architectures "
                "with post_expert_norm; use --moe-experts onesided"
            )
        S, dzf = self.sums, dz.float()
        self.Ad += _blocks(dz if S != "ieee" else dzf, sums=S)
        self.ntok += x.shape[0]
        T, k = idx.shape
        flat = idx.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.E)[: self.E].tolist()
        tok, wts = order // k, w.reshape(-1)[order].float()

        def _accum_expert(e: int, t: torch.Tensor, g: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor) -> None:
            gu = F.linear(x[t], w_gu).float()
            De = dzf[t]
            dh = (De @ w_dn.float()) if S == "ieee" else _mm32(dz[t], w_dn, S)
            sw = g.sqrt()[:, None]
            if not self.gated:
                with torch.enable_grad():
                    ug = gu.detach().requires_grad_(True)
                    fn = self.gate if self.gate is not None else (lambda z: F.relu(z).square())
                    (du,) = torch.autograd.grad(fn(ug).sum(), (ug,))
                self.Ru[e] += _blocks(dh * du * sw, sums=S)
            elif self.gate is not None:
                a, b = gu.chunk(2, dim=-1)
                with torch.enable_grad():
                    ag, bg = a.detach().requires_grad_(True), b.detach().requires_grad_(True)
                    da, db = torch.autograd.grad(self.gate(torch.cat([ag, bg], dim=-1)).sum(), (ag, bg))
                self.Rg[e] += _blocks(dh * da * sw, sums=S)
                self.Ru[e] += _blocks(dh * db * sw, sums=S)
            elif self.limit is None:
                a, b = gu.chunk(2, dim=-1)
                self.Rg[e] += _blocks(dh * b * _silu_grad(a) * sw, sums=S)
                self.Ru[e] += _blocks(dh * F.silu(a) * sw, sums=S)
            else:
                a, b = gu.chunk(2, dim=-1)
                L = self.limit
                ac, bc = a.clamp(max=L), b.clamp(-L, L)
                self.Rg[e] += _blocks(dh * bc * (_silu_grad(ac) * (a < L)) * sw, sums=S)
                self.Ru[e] += _blocks(dh * (F.silu(ac) * ((b > -L) & (b < L))) * sw, sums=S)
            self.Rd[e] += _blocks(De * sw, sums=S)
            self.gsum[e] += g.double().sum()
            self.n[e] += int(t.shape[0])

        offs_all = [0]
        for c in counts:
            offs_all.append(offs_all[-1] + c)
        offloaded = (ex.gate_up_proj.device != x.device) or (ex.down_proj.device != x.device)
        if not offloaded:
            for e in range(self.E):
                s0, s1 = offs_all[e], offs_all[e + 1]
                if s0 != s1:
                    _accum_expert(
                        e, tok[s0:s1], wts[s0:s1],
                        expert_to_device(ex.gate_up_proj[e], x.device),
                        expert_to_device(ex.down_proj[e], x.device),
                    )
            return
        from fitq.convert.arch import _offload_chunk_size
        chunk, dev = _offload_chunk_size(ex, self.E), x.device
        for c0 in range(0, self.E, chunk):
            c1 = min(self.E, c0 + chunk)
            if offs_all[c0] == offs_all[c1]:
                continue
            gu_c = expert_to_device(ex.gate_up_proj[c0:c1], dev, non_blocking=True)
            dn_c = expert_to_device(ex.down_proj[c0:c1], dev, non_blocking=True)
            for e in range(c0, c1):
                s0, s1 = offs_all[e], offs_all[e + 1]
                if s0 != s1:
                    _accum_expert(e, tok[s0:s1], wts[s0:s1], gu_c[e - c0], dn_c[e - c0])
            del gu_c, dn_c

    def result(self) -> dict:
        return {**{k: getattr(self, k).cpu() for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n")}, "ntok": self.ntok}


class _Capture:
    """Per-block hooks capturing dense linear ``H_out`` and (when MoE) routed-expert taps + output gradients."""

    def __init__(self, arch, module, moe_layer, prec: _Ieee, dev, what: str, init: dict | None = None,
                 sums: str = "ieee", experts_hout: bool = True, layer_idx: int | None = None,
                 width_map: dict[str, str] | None = None, experts_mode: str = "off",
                 only_names: set[str] | None = None, fp64_gram: bool = False,
                 row_masks: torch.Tensor | None = None):
        self.prec, self.what, self.sums, self.fp64_gram = prec, what, sums, bool(fp64_gram)
        self.row_masks = row_masks
        self.dense: dict[str, torch.Tensor] = {}
        lin = [
            (n, m) for n, m in module.named_modules()
            if isinstance(m, nn.Linear)
            and (
                (n in only_names)
                if only_names is not None
                else _keep_dense_linear(arch, layer_idx, n, width_map, experts_mode)
            )
        ]
        self.names = [n for n, _ in lin]
        self.handles = [m.register_forward_hook(self._fwd(n)) for n, m in lin]
        self.ex = arch.experts(moe_layer) if (experts_hout and not self.fp64_gram) else None
        self.rec, self.dz, self._row, self.pend = {}, {}, threading.local(), []
        if self.ex is not None:
            st_obj = getattr(arch, "st", None)
            caps = getattr(st_obj, "caps", None)
            if caps is not None and not caps.supports_twosided_experts:
                raise NotImplementedError(
                    "two-sided expert output statistics (--moe-experts twosided) are not supported on architectures "
                    "with post_expert_norm; use --moe-experts onesided"
                )
            st_arch = getattr(st_obj, "arch", None) or {}
            if (st_arch.get("experts") or {}).get("gate_grad") == "module":
                self.stats = _ExpertStats(self.ex, dev, None, sums, gate=self.ex._apply_gate)
            else:
                if arch.tc.hidden_act != "silu":
                    raise HoutError(f"expert activation {arch.tc.hidden_act!r}: defined for silu or gate_grad='module'")
                self.stats = _ExpertStats(self.ex, dev, _swiglu_limit(arch, self.ex), sums)
            self._ex_fwd = fwd = self.ex.forward
            if init is not None and init.get("stats") is not None:
                for k in ("Rg", "Ru", "Rd", "Ad", "gsum", "n"):
                    getattr(self.stats, k).copy_(init["stats"][k])
                self.stats.ntok = init["stats"]["ntok"]
                self.pend = [tuple(t.to(dev) for t in p) for p in init["pend"]]

            def tapped(hidden_states, top_k_index, top_k_weights):
                if torch.is_grad_enabled():
                    self.rec.setdefault(self._row.i, []).append(
                        (hidden_states.detach(), top_k_index.detach(), top_k_weights.detach()))
                return fwd(hidden_states, top_k_index, top_k_weights)

            self.ex.forward = tapped

            def moe_out(mod, inp, out):
                if not torch.is_tensor(out):
                    raise HoutError(f"{what}: MoE block output is a {type(out).__name__}, expected a tensor")
                if out.requires_grad:
                    r = self._row.i
                    out.register_hook(lambda g: self.dz.setdefault(r, []).append(g.detach().reshape(-1, g.shape[-1])))

            self.handles.append(arch.moe_block(moe_layer).register_forward_hook(moe_out))
        if init is not None:
            keep_set = set(self.names)
            self.dense = {
                n: (t.to(dev, dtype=torch.float64) if self.fp64_gram else t.to(dev))
                for n, t in init["dense"].items()
                if n in keep_set
            }

    def _fwd(self, name):
        def f(mod, inp, out):
            if out.requires_grad:
                row_i = getattr(self._row, "i", None)
                out.register_hook(self._bwd(name, row_i))
        return f

    def _bwd(self, name, row_i: int | None = None):
        def h(g):
            g2 = g.reshape(-1, g.shape[-1])
            if self.row_masks is not None and row_i is not None:
                rm = self.row_masks[row_i].reshape(-1).to(dtype=torch.bool)
                if rm.numel() == g2.shape[0]:
                    g2 = g2[rm.to(g2.device)]
                elif rm.numel() > 0 and g2.shape[0] % rm.numel() == 0:
                    g2 = g2[rm.repeat_interleave(g2.shape[0] // rm.numel()).to(g2.device)]
                if g2.shape[0] == 0:
                    if name not in self.dense:
                        dt = torch.float64 if self.fp64_gram else torch.float32
                        self.dense[name] = torch.zeros(g.shape[-1], g.shape[-1], dtype=dt, device=g.device)
                    return
            acc = self.dense.get(name)
            if self.fp64_gram:
                from fitq.convert.syrk import _fp64_gram_add_
                if acc is None:
                    acc = self.dense[name] = torch.zeros(g2.shape[1], g2.shape[1], dtype=torch.float64, device=g2.device)
                _fp64_gram_add_(acc, g2)
                return
            if acc is None:
                acc = self.dense[name] = torch.zeros(g2.shape[1], g2.shape[1], device=g2.device)
            _gram_add(acc, g2, self.sums)
        return h

    def set_row(self, i: int) -> None:
        """The row whose forward runs next on the calling thread (keys its expert tap and MoE output gradient)."""
        self._row.i = i

    def row_done(self, i: int) -> None:
        """After a row's backward: the expert tap's record and the MoE output gradient go to the stats (row order)."""
        if self.ex is None:
            return
        rec, dz = self.rec.pop(i, []), self.dz.pop(i, [])
        if len(rec) != 1 or len(dz) != 1:
            raise HoutError(f"{self.what} row {i}: {len(rec)} expert calls / {len(dz)} MoE output gradients "
                            f"recorded, expected 1 / 1")
        xm, idx, w = rec[0]
        dz0 = dz[0]
        if self.row_masks is not None:
            rm = self.row_masks[i].reshape(-1).to(dtype=torch.bool)
            if rm.numel() == xm.shape[0]:
                rm_dev = rm.to(xm.device)
                xm, idx, w, dz0 = xm[rm_dev], idx[rm_dev], w[rm_dev], dz0[rm_dev]
                if xm.shape[0] == 0:
                    return
        self.pend.append((xm, idx, w, dz0))
        if sum(p[0].shape[0] for p in self.pend) >= EXPERT_PEND:
            self.flush()

    def flush(self) -> None:
        if self.ex is not None and self.pend:
            self.stats.add(self.ex, *[torch.cat([p[j] for p in self.pend]) for j in range(4)])
            self.pend = []

    def _detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if self.rec or self.dz:
            raise HoutError(f"{self.what}: unconsumed expert taps/grads for rows {sorted(set(self.rec) | set(self.dz))}")
        if self.ex is not None:
            self.ex.forward = self._ex_fwd

    def non_psd_dense(self, tol: float = 1e-3) -> list[str]:
        """Return kept dense linear names whose accumulated Gram fails ``is_gram_psd``."""
        if not self.dense:
            return []
        from fitq.convert.syrk import is_gram_psd
        return [n for n in self.names if n in self.dense and not is_gram_psd(self.dense[n], tol=tol)]

    def state(self) -> dict:
        """Running sums to carry into the next row chunk or loop application (no flush)."""
        self.prec.check()
        self._detach()
        st = {"dense": {n: t.cpu() for n, t in self.dense.items()}, "stats": None, "pend": []}
        if self.ex is not None:
            st["stats"] = self.stats.result()
            st["pend"] = [tuple(t.cpu() for t in p) for p in self.pend]
        return st

    def result(self) -> dict:
        self.prec.check()
        self.flush()
        self._detach()
        missing = [n for n in self.names if n not in self.dense]
        if missing:
            raise HoutError(f"{self.what}: no gradient reached linear(s) {missing}")
        out = {"dense": {n: self.dense[n].cpu() for n in self.names}}
        if self.ex is not None:
            out["experts"] = self.stats.result()
        for kind, d in (("dense", out["dense"]), ("experts", out.get("experts", {}))):
            for k, v in d.items():
                if torch.is_tensor(v) and v.is_floating_point() and not _finite(v):
                    raise HoutError(f"{self.what}: non-finite {kind} statistic {k}")
        return out


def _draw_name(name: str, k: int) -> str:
    """layer003.pt -> layer003.d1.pt (--keep-draws: label draw k's own statistics)"""
    stem, ext = name.rsplit(".", 1)
    return f"{stem}.d{k}.{ext}"


def _add_draw(acc: dict, res: dict, what: str) -> dict:
    """Statistics of draws 0..k-1 (acc) plus draw k (res): the label-dependent fp32 sums added (dense, EXPERT_SUMS);
    gsum / n / ntok are forward quantities, equal in every draw (checked, acc's kept)."""
    if sorted(acc["dense"]) != sorted(res["dense"]) or ("experts" in acc) != ("experts" in res):
        raise HoutError(f"{what}: the label draws captured different statistics")
    out = {"dense": {n: acc["dense"][n] + res["dense"][n] for n in acc["dense"]}}
    if "experts" in acc:
        ea, eb = acc["experts"], res["experts"]
        for k in ("gsum", "n", "ntok"):
            if not (torch.equal(ea[k], eb[k]) if torch.is_tensor(ea[k]) else ea[k] == eb[k]):
                raise HoutError(f"{what}: expert {k} differs between label draws (the forward is not deterministic)")
        out["experts"] = dict(ea, **{k: ea[k] + eb[k] for k in EXPERT_SUMS})
    return out


def _mean_draws(acc: dict, K: int) -> dict:
    """Sum over the K draws -> mean (the label-dependent sums divided by K once, in fp32)."""
    out = {"dense": {n: v / K for n, v in acc["dense"].items()}}
    if "experts" in acc:
        out["experts"] = dict(acc["experts"], **{k: acc["experts"][k] / K for k in EXPERT_SUMS})
    return out


def _LayerReads(arch, read_threads: int = 4) -> LayerPrefetcher:
    return LayerPrefetcher(arch, read_threads=read_threads, thread_prefix="hout-layer-read")


# ----------------------------------------------------------------------------------------------------------------------
# rows in flight
# ----------------------------------------------------------------------------------------------------------------------

def _run_rows(items, fwd, done, threads: int, guard, back=None) -> None:
    """Run ``fwd(i, item) -> [back(i, out)] -> done(i, out)`` in strict row order (``threads > 1`` overlaps host CPU)."""
    items = iter(items)
    for i, it in enumerate(items):
        guard()
        out = fwd(i, it)
        if back is not None:
            back(i, out)
        done(i, out)
        if threads > 1:
            break
    else:
        return
    cdev = torch.cuda.current_device() if torch.cuda.is_initialized() else None
    bind = (lambda: torch.cuda.set_device(cdev)) if cdev is not None else (lambda: None)
    nf = max(1, threads - 1) if back is not None else threads
    fx = ThreadPoolExecutor(nf, thread_name_prefix="hout-fwd", initializer=bind)
    bx = ThreadPoolExecutor(1, thread_name_prefix="hout-bwd", initializer=bind) if back is not None else None
    q: deque = deque()
    last = None

    def settle():
        nonlocal last
        if last is not None:
            i, out, f = last
            last = None
            f.result()
            done(i, out)

    def take():
        nonlocal last
        i, f = q.popleft()
        out = f.result()
        if bx is None:
            done(i, out)
            return
        settle()
        last = (i, out, bx.submit(back, i, out))

    try:
        for i, it in enumerate(items, start=1):
            guard()
            q.append((i, fx.submit(fwd, i, it)))
            if len(q) >= nf + 1:
                take()
        while q:
            take()
        settle()
    finally:
        for _, f in q:
            f.cancel()
        fx.shutdown(wait=True, cancel_futures=True)
        if bx is not None:
            bx.shutdown(wait=True)


# ----------------------------------------------------------------------------------------------------------------------
# the build
# ----------------------------------------------------------------------------------------------------------------------
def _device_name(dev) -> str:
    d = torch.device(dev)
    return torch.cuda.get_device_name(d) if d.type == "cuda" else d.type


def sampled_grad(logits: torch.Tensor, gen_seed: int, scale: torch.Tensor | None = None,
                 valid_mask: torch.Tensor | None = None):
    """dL/dlogits = softmax - onehot of sampled labels (blocked over GRAD_BLOCK tokens, optionally scaled/masked per token)."""
    with torch.no_grad():
        T, dev = logits.shape[0], logits.device
        if valid_mask is not None:
            vm = valid_mask.reshape(-1).to(device=dev, dtype=torch.bool)
            if vm.numel() != T:
                raise HoutError(f"sampled_grad: valid_mask length {vm.numel()} != logits length {T}")
            out_g = torch.zeros_like(logits)
            active_idx = torch.nonzero(vm, as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                return out_g, 0.0
            sub_scale = scale.to(dev).index_select(0, active_idx) if scale is not None else None
            g_sub, ce = sampled_grad(logits.index_select(0, active_idx), gen_seed, sub_scale, valid_mask=None)
            out_g.index_copy_(0, active_idx, g_sub)
            return out_g, ce
        gen = torch.Generator(device=dev).manual_seed(gen_seed)
        out_g = torch.empty_like(logits)
        ce_parts: list[torch.Tensor] = []
        for b0 in range(0, T, GRAD_BLOCK):
            b1 = min(T, b0 + GRAD_BLOCK)
            probs = torch.softmax(logits[b0:b1].float(), dim=-1)
            y = torch.multinomial(probs, 1, generator=gen)[:, 0]
            ar = torch.arange(probs.shape[0], device=dev)
            ce_parts.append(torch.log(probs[ar, y].clamp_min(1e-30)).sum())
            probs[ar, y] -= 1.0
            blk = probs.to(logits.dtype)
            if scale is not None:
                blk = (blk.float() * scale[b0:b1].to(dev)[:, None]).to(blk.dtype)
            out_g[b0:b1] = blk
            del probs, blk
        ce = sum(-float(v) for v in torch.stack(ce_parts).cpu().tolist()) if ce_parts else 0.0
        return out_g, ce


def build(arch, ids: torch.Tensor, out_dir, seed: int = 0, text: dict | None = None, work_dir=None,
          budget_min: float | None = None, log=print, row0: int = 0, labels: int = 1, posw: dict | None = None,
          row_threads: int = 1, experts: str = "loop", row_chunk: int | None = None, chunk_dir=None,
          sums: str = "ieee", segment: int = 1, grad_dir=None, keep_draws: bool = False,
          keep_work: bool = False, kl_mask: torch.Tensor | None = None,
          width_map=None, valid_mask: torch.Tensor | None = None) -> Path:
    """Build layer-streamed output-side Fisher statistics for ``arch`` on ``ids`` into ``out_dir``."""
    t0 = _clock()
    deadline = None if budget_min is None else t0 + 60.0 * budget_min
    out = Path(out_dir)
    work = Path(work_dir) if work_dir is not None else out / "work"
    if not (torch.is_tensor(ids) and ids.dim() == 2 and ids.dtype == torch.int64):
        raise HoutError(f"ids must be an int64 [rows, seq_len] tensor, got {getattr(ids, 'dtype', type(ids))} "
                        f"{tuple(getattr(ids, 'shape', ()))}")
    ids = ids.cpu().contiguous()
    N, S = ids.shape
    rows_sha = ids_sha256(ids)
    if not text or not {"text_id", "ids_sha256", "rows"} <= set(text):
        raise HoutError(f"text must give text_id, ids_sha256 and rows, got {text!r}")
    if text["rows"] != N:
        raise HoutError(f"text {text['text_id']}: the text dict says {text['rows']} rows, {N} token rows passed in")
    if text.get("base_ids_sha256", rows_sha) != rows_sha:
        raise HoutError(f"text {text['text_id']}: base_ids_sha256 of the text dict does not match the token rows")
    for name_i, val_i in (("labels", labels), ("row_threads", row_threads), ("segment", segment)):
        if isinstance(val_i, bool) or not isinstance(val_i, int) or val_i < 1:
            raise HoutError(f"{name_i} must be an int >= 1, got {val_i!r}")
    K = labels
    if keep_draws and K < 2:
        raise HoutError("keep_draws (--keep-draws) needs --hout-labels >= 2")
    if experts not in EXPERT_MODES:
        raise HoutError(f"experts must be one of {EXPERT_MODES}, got {experts!r}")
    if sums not in SUM_MODES:
        raise HoutError(f"sums must be one of {SUM_MODES}, got {sums!r}")
    if segment > 1 and row_threads > 1:
        raise HoutError("--segment > 1 runs its rows one at a time: use --row-threads 1")
    wm_groups, wm_sha = _load_width_map_groups(width_map)
    commit, dev = converter_commit(), arch.dev
    sig = dict(builder=BUILDER, version=VERSION, model=arch.identity(), text=dict(text), rows=N, seq_len=S, seed=seed,
               rows_sha256=rows_sha, dtype=str(arch.dtype), device=_device_name(dev), code_sha256=code_sha256(arch.st),
               torch=torch.__version__, transformers=__import__("transformers").__version__)
    if row0:
        sig["row0"] = row0
    if K > 1:
        sig["labels_k"] = K
    if keep_draws:
        sig["keep_draws"] = True
    if posw is not None:
        if tuple(posw["sqrt"].shape) != (N, S) or posw["sqrt"].dtype != torch.float32:
            raise HoutError(f"position weights {tuple(posw['sqrt'].shape)} {posw['sqrt'].dtype} for token rows {(N, S)}")
        sig["position_weights"] = json.loads(json.dumps(posw["rec"]))
    if valid_mask is not None:
        if not (torch.is_tensor(valid_mask) and valid_mask.ndim == 2 and tuple(valid_mask.shape) == (N, S)):
            raise HoutError(f"valid_mask {tuple(getattr(valid_mask, 'shape', ()))} for token rows {(N, S)}")
        valid_mask = valid_mask.detach().cpu().to(torch.bool).contiguous()
        if bool(valid_mask.all().item()):
            valid_mask = None
        else:
            sig["valid_mask_sha256"] = _mask_sha256(valid_mask)
    kl_scale: torch.Tensor | None = None
    if kl_mask is not None:
        if not (torch.is_tensor(kl_mask) and kl_mask.ndim == 2 and tuple(kl_mask.shape) == (N, S)):
            raise HoutError(f"kl_mask {tuple(getattr(kl_mask, 'shape', ()))} for token rows {(N, S)}")
        eff_kl = (kl_mask.detach().cpu().to(torch.bool) & valid_mask) if valid_mask is not None else kl_mask
        kl_scale = _kl_mask_to_hout_scale(eff_kl)
        if valid_mask is not None:
            kl_scale = kl_scale * valid_mask.float()
        sig["kl_mask_sha256"] = _kl_mask_sha256(kl_mask)
    if wm_sha is not None:
        sig["width_map_sha256"] = wm_sha
    arith = arith_record(experts, sums)
    if arith:
        sig["arith"] = arith
    if row_threads > 1 and "fla" in arith:
        raise HoutError("--row-threads > 1 with fla's Triton kernels: not thread-safe; use --row-threads 1")
    L, CW = arch.n_layers, arch.W
    names = [f"layer{l:03d}.pt" for l in range(L)]
    mtp = bool(arch.has_mtp)
    all_files = names + (["mtp.pt"] if mtp else [])
    if keep_draws:
        all_files += [_draw_name(n, k) for n in list(all_files) for k in range(K)]
    sched = list(getattr(arch, "schedule", None) or [(j, 0) for j in range(L)])
    looped = [j for j, _ in sched] != list(range(L))
    compact_history = looped or _has_history(arch)
    A = len(sched)
    app_kw = (lambda a: {"app": a}) if looped else (lambda a: {})
    if looped and (K > 1 or segment > 1 or (row_chunk is not None and row_chunk < N)):
        raise HoutError(f"looped layers ({A} applications of {L} layers): --hout-labels 1, --segment 1, no --row-chunk only")
    if compact_history and segment > 1:
        raise HoutError(f"history-carried architecture ({L} layers): one layer step at a time (--segment 1)")

    man_p = out / "manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        want = {k: pathfree(sig.get(k)) for k in DATA_KEYS}
        have = {k: pathfree(man.get("signature", {}).get(k)) for k in DATA_KEYS}
        if want != have:
            raise HoutError(f"{out}: holds the statistics of another run ({_sig_diff(have, want)})")
        if sorted(man.get("files", {})) != sorted(all_files):
            raise HoutError(f"{man_p}: lists {len(man.get('files', {}))} files, model needs {len(all_files)} ({'with' if mtp else 'without'} MTP)")
        for n in all_files:
            if not (out / n).exists():
                raise HoutError(f"{out}/{n}: statistics file missing (the manifest lists it)")
        log(f"hout: {out} complete (manifest matches)")
        return out

    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    st_p = work / "state.json"
    if st_p.exists():
        st = json.loads(st_p.read_text())
        if pathfree(st["sig"]) != pathfree(sig):
            raise HoutError(f"{work}: state of another run ({_sig_diff(st['sig'], sig)}); delete {work} and {out} to restart")
    else:
        stale = [n for n in all_files if (out / n).exists()]
        if stale:
            raise HoutError(f"{out}: statistics files without a state ({stale[:3]}...): output of another run")
        st = dict(sig=sig, phase="fwd", next=0, gpar=0, files={}, secs={k: [] for k in ("fwd", "head", "mtp", "bwd")},
                  ce=None, ce_mtp=None, jobs=[])
    for k_d, v_d in (("draw", 0), ("acc", {}), ("ce_draws", []), ("ce_mtp_draws", []), ("chunk", 0),
                     ("ce_acc", [0.0] * K), ("ce_mtp_acc", [0.0] * K), ("ce_acc0", [0.0] * K),
                     ("ce_mtp_acc0", [0.0] * K), ("carry", {})):
        st.setdefault(k_d, v_d)
    C = N if row_chunk is None or row_chunk >= N else int(row_chunk)
    if C < 1:
        raise HoutError(f"row_chunk must be >= 1, got {row_chunk!r}")
    if st_p.exists() and "chunk_rows" not in st:
        C, chunk_dir = N, None
        log(f"hout: {work} began as one pass; it resumes so (row chunks only for new builds)")
    if st.setdefault("chunk_rows", C) != C:
        log(f"hout: {work} runs in row chunks of {st['chunk_rows']} (asked {C}): it resumes with its own")
        C = st["chunk_rows"]
    nchunks = -(-N // C)
    wdir = Path(st.setdefault("chunk_dir", str(chunk_dir) if chunk_dir is not None else None) or work)
    wdir.mkdir(parents=True, exist_ok=True)
    if wdir != work and wdir.name.startswith("fitq-"):
        from fitq.convert.runtime.ux import register_shm_cleanup_path, write_shm_owner_meta

        write_shm_owner_meta(wdir, kind="hout")
        register_shm_cleanup_path(wdir)
    if st_p.exists() and "grad_dir" not in st:
        grad_dir = None
    gdir = Path(st.setdefault("grad_dir", str(grad_dir) if grad_dir is not None else None) or wdir)
    gdir.mkdir(parents=True, exist_ok=True)
    if st_p.exists() and "segment" not in st:
        segment = 1
    if st.setdefault("segment", segment) != segment:
        log(f"hout: {work} runs in segments of {st['segment']} layers (asked {segment}): it resumes with its own")
    SEG = st["segment"]
    if SEG > 1 and nchunks > 1:
        raise HoutError(f"--segment {SEG} with row chunks ({nchunks} chunks of {C} rows): segments are one pass only")
    if SEG > 1 and compact_history:
        raise HoutError(f"--segment {SEG} with history-carried architecture: one layer step at a time (--segment 1)")
    if nchunks > 1 and st["phase"] in (HoutPhase.FWD.value, HoutPhase.HEAD.value, HoutPhase.MTP.value, HoutPhase.BWD.value):
        ph_cur = HoutPhase(st["phase"])
        def _need_x(idx: int) -> list[Path]:
            return ([wdir / f"x{j:03d}.bin" for j in sorted({j for js in arch.history_refs(idx).values() for j in js if j > 0})]
                    if compact_history else [wdir / f"x{idx:03d}.bin"])
        need_files: list[Path] = []
        if ph_cur == HoutPhase.FWD and st["next"] > 0:
            need_files.extend(_need_x(st["next"]))
        elif ph_cur in (HoutPhase.HEAD, HoutPhase.MTP):
            need_files.extend(_need_x(A))
        elif ph_cur == HoutPhase.BWD:
            need_files.append(gdir / f"g{st['gpar']}.bin")
            if st["next"] > 0:
                need_files.extend(_need_x(st["next"]))
        missing_ephemeral = [p for p in need_files if not p.exists()]
        if missing_ephemeral:
            if K > 1 and st["draw"] > 0:
                raise HoutError(f"hout: chunk {st['chunk'] + 1}/{nchunks} lost ephemeral work files {[str(p) for p in missing_ephemeral]} "
                                f"mid-multi-draw (draw {st['draw']}/{K}); use a persistent --chunk-dir or fresh --work")
            log(f"hout: chunk {st['chunk'] + 1}/{nchunks}: work files {[p.name for p in missing_ephemeral]} in {wdir} are gone; restarting chunk")
            st.update(phase=HoutPhase.FWD.value, next=0, gpar=0, draw=0,
                      ce_acc=list(st["ce_acc0"]), ce_mtp_acc=list(st["ce_mtp_acc0"]))
    st["jobs"].append(dict(commit=commit, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    _atomic_json(st_p, st)

    def span() -> tuple[int, int]:
        """(first row, rows) of the current chunk"""
        r0 = st["chunk"] * C
        return r0, min(N, r0 + C) - r0

    def last_chunk() -> bool:
        return st["chunk"] == nchunks - 1

    def ctag() -> str:
        r0, n = span()
        return f" [rows {r0}-{r0 + n - 1}, chunk {st['chunk'] + 1}/{nchunks}]" if nchunks > 1 else ""

    def X(l: int, create=False) -> _Rows:
        # history-carried layers (looped or unlooped AttnRes): x<j> holds only history entry j
        # (application j-1's output hidden state, width D); every application's input state is
        # rebuilt from the history (arch.history_refs / history_pack), not stored at full width CW.
        return _Rows(wdir / f"x{l:03d}.bin", (span()[1], S, arch.D if compact_history else CW), arch.dtype, create, dev=dev)

    def G(par: int, create=False) -> _Rows:
        return _Rows(gdir / f"g{par}.bin", (span()[1], S, CW), arch.dtype, create, dev=dev)

    def _load_checked(p: Path, expected_sha: str | None, label: str, *, weights_only: bool | None = False) -> dict:
        if not p.exists() or file_sha256(p) != expected_sha:
            raise HoutError(f"{p}: {label} missing or altered; delete {work} and the output to restart")
        return torch.load(p, map_location="cpu") if weights_only is None else torch.load(p, map_location="cpu", weights_only=weights_only)

    def _save_checked(p: Path, obj: dict, table: dict, key: str | None = None) -> Path:
        p.parent.mkdir(exist_ok=True)
        table[p.name if key is None else key] = atomic_hash_torch_save(obj, p)
        return p

    def carry_in(name: str, k: int) -> dict | None:
        if st["chunk"] == 0:
            return None
        p = work / "carry" / f"c{st['chunk'] - 1}_k{k}_{name}"
        return _load_checked(p, st["carry"].get(p.name), "carried sums")

    def carry_out(name: str, k: int, state: dict) -> Path:
        return _save_checked(work / "carry" / f"c{st['chunk']}_k{k}_{name}", state, st["carry"])

    def loop_in(l: int, j: int) -> dict:
        p = work / "loop" / f"{names[l]}.a{j:03d}"
        return _load_checked(p, st.get("loop", {}).get(p.name), "sums of an earlier application")

    def loop_out(l: int, j: int, state: dict) -> Path:
        return _save_checked(work / "loop" / f"{names[l]}.a{j:03d}", state, st.setdefault("loop", {}))

    def loop_drop(l: int, j: int) -> None:
        p = work / "loop" / f"{names[l]}.a{j:03d}"
        p.unlink(missing_ok=True)
        if st.get("loop", {}).pop(p.name, None) is not None:
            _atomic_json(st_p, st)

    def guard(kind: str, what: str) -> None:
        if deadline is not None:
            est = max(st["secs"][kind][-3:]) if st["secs"][kind] else 0.0
            if _clock() + est > deadline:
                raise Budget(f"budget: {what} (about {est:.0f}s) does not fit; stopped at a step boundary (resumable)")

    def row_guard(what: str) -> None:
        prec.check()
        if deadline is not None and _clock() > deadline:
            raise Budget(f"budget reached inside {what}; the step is redone on resume")

    needed_dense_layers = (
        [l for l in range(L) if _layer_needs_dense_hout(arch, l, wm_groups, experts)]
        if experts == "off" else list(range(L))
    )
    _all_dense_skipped = bool(experts == "off" and not needed_dense_layers and not mtp)
    min_needed_layer = (
        (min(needed_dense_layers) if needed_dense_layers else L)
        if (experts == "off" and not looped) else 0
    )
    min_bwd_layer = ((min_needed_layer // SEG) * SEG) if (SEG > 1 and min_needed_layer < L) else min(min_needed_layer, L)

    save_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hout-save")
    save_q: deque = deque()

    def _drain_saves(max_keep: int = 0, *, nonblocking: bool = False) -> bool:
        drained = False
        while len(save_q) > max_keep:
            if nonblocking and not save_q[0][1].done():
                break
            k_f, fut = save_q.popleft()
            st["files"][k_f] = fut.result()
            drained = True
        return drained

    def done_step(kind: str, ts: float, **upd) -> None:
        _drain_saves(0, nonblocking=True)
        st["secs"][kind] = (st["secs"][kind] + [_clock() - ts])[-8:]
        st.update(upd)
        _atomic_json(st_p, st)

    def free():
        free_cuda_mem(torch.device(dev), min_free_gib=8.0)

    def save(name: str, res: dict, *, async_ok: bool = True) -> Path:
        p = out / name
        p.parent.mkdir(exist_ok=True)
        if async_ok:
            _drain_saves(max_keep=1)
            save_q.append((name, save_pool.submit(atomic_hash_torch_save, res, p)))
            return p
        st["files"][name] = atomic_hash_torch_save(res, p)
        return p

    def store(name: str, res: dict, k: int) -> Path:
        if K == 1:
            return save(name, res)
        if keep_draws:
            save(_draw_name(name, k), res)
        if k:
            prev = work / f"acc{k - 1}_{name}"
            res = _add_draw(_load_checked(prev, st["acc"].get(prev.name), "label-draw accumulator", weights_only=None),
                            res, f"{name} draw {k}")
            st["acc"].pop(prev.name)
        if k == K - 1:
            return save(name, _mean_draws(res, K))
        return _save_checked(work / f"acc{k}_{name}", res, st["acc"])

    def drop_acc(name: str, k: int) -> None:
        if K > 1 and k:
            (work / f"acc{k - 1}_{name}").unlink(missing_ok=True)

    def inputs(src, a: int):
        """Application (= layer without a loop) a's input rows of the current chunk: the embedding (the first,
        recomputed) or the stored hidden states (read ahead); history-carried layers: rebuilt from the history."""
        r0, n = span()
        if compact_history:
            return state_rows(a)
        return (arch.embed(ids[r0 + i:r0 + i + 1]) for i in range(n)) if a == 0 else src.rows(dev)

    def state_rows(a: int):
        """looped layers: application a's input state per row, from the history files it refers to (x<j>, j >= 1) and
        the recomputed embedding (j = 0)"""
        r0, n = span()
        need = sorted({j for js in arch.history_refs(a).values() for j in js})
        readers = {j: X(j) for j in need if j > 0}
        its = {j: rd.rows(dev) for j, rd in readers.items()}
        try:
            for i in range(n):
                with torch.no_grad():
                    hist = {j: next(it) for j, it in its.items()}
                    if 0 in need:
                        hist[0] = arch.history_out(arch.embed(ids[r0 + i:r0 + i + 1]))
                    packed = arch.history_pack(a, hist)
                yield packed
        finally:
            for rd in readers.values():
                rd.close()

    def seg_layers(seq: list, after: int | None) -> dict:
        lay = {}
        for j, l in enumerate(seq):
            lay[l] = reads.build(l, seq[j + 1] if j + 1 < len(seq) else after)
            _set_experts(arch, lay[l], experts)
        return lay

    from fitq.convert.runtime.ux import RollingProgress
    fwd_prog = RollingProgress(max(1, (L + SEG - 1) // SEG) if SEG > 1 else A, disk_path=out, unit="step")
    bwd_prog = RollingProgress(max(1, (L + SEG - 1) // SEG) if SEG > 1 else A, disk_path=out, unit="step")

    def _step_fwd() -> None:
        """Unified forward step for both ``SEG == 1`` (incl. looped/history/row_threads) and ``SEG > 1``."""
        a = st["next"]
        is_seg = SEG > 1
        e = min(L, a + SEG) if is_seg else (a + 1)
        seq = list(range(a, e)) if is_seg else [sched[a][0]]
        nxt_pref = (e if e < L else None) if is_seg else (sched[a + 1][0] if a + 1 < A else None)
        tag = f"layers {a}-{e - 1}" if is_seg else (f"layer {seq[0]}" + (f" (application {a}/{A})" if looped else ""))
        guard("fwd", f"forward {tag}")
        ts, w0 = _clock(), time.time()
        lay = seg_layers(seq, nxt_pref)
        w1 = time.time()
        src = X(a) if a else None
        dst = X(e, create=True)
        fins = {l: _FiniteRows(f"forward {f'layer {l}' if is_seg else tag} row {{i}}: non-finite hidden states") for l in seq}

        def fwd(i, x):
            r = span()[0] + i
            with torch.no_grad():
                for l in seq:
                    x = arch.run_layer(lay[l], l, x, ids[r:r + 1], **({} if is_seg else app_kw(a)))
                    if is_seg:
                        fins[l].add(i, x)
            return x

        def done(i, y):
            if not is_seg:
                fins[seq[0]].add(i, y)
            dst.put(i, arch.history_out(y) if compact_history else y)

        r0, n = span()
        with torch.no_grad(), arch.ple_cache(seq, ids[r0:r0 + n]):
            _run_rows(inputs(src, a), fwd, done, 1 if is_seg else row_threads, lambda: row_guard(f"forward {tag}"))
        for f in fins.values():
            f.check()
        w2 = time.time()
        dst.close()
        if src is not None:
            src.close()
        w3 = time.time()
        lay.clear()
        del src, dst
        free()
        done_step("fwd", ts, **_next_hout_step(
            HoutPhase.FWD, cur_next=a, gpar=st["gpar"], draw=st["draw"], chunk=st["chunk"],
            A=L if is_seg else A, K=K, nchunks=nchunks, mtp=mtp, seg_end=e if is_seg else None,
        ))
        fwd_prog.record(st["secs"]["fwd"][-1])
        fwd_stat = fwd_prog.format_status()
        log(f"hout: forward {tag}/{L}{'' if is_seg else ctag()} {st['secs']['fwd'][-1]:.0f}s "
            f"(layer read {w1 - w0:.1f}s, rows {w2 - w1:.1f}s, files closed {w3 - w2:.1f}s"
            + (f"; {fwd_stat}" if fwd_stat else "") + ")")

    def _step_bwd() -> None:
        """Unified backward step for both ``SEG == 1`` (incl. looped/row_threads/chunks) and ``SEG > 1``."""
        top = st["next"]
        is_seg = SEG > 1
        c = (top // SEG * SEG) if is_seg else top
        k = st["draw"]
        dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
        seq_rev = list(range(top, c - 1, -1)) if is_seg else [sched[top][0]]
        nxt_pref = (
            (c - 1 if c > min_bwd_layer else None)
            if is_seg else (sched[top - 1][0] if top > min_bwd_layer else None)
        )
        lapps = [] if is_seg else [j for j, (m, _) in enumerate(sched) if m == seq_rev[0]]
        later = [j for j in lapps if j > top]
        first_app = True if is_seg else (top == lapps[0])
        ltag = f"layers {top}-{c}" if is_seg else (f"layer {seq_rev[0]}" + (f" (application {top}/{A})" if looped else ""))
        guard("bwd", f"backward {ltag}")
        ts, w0 = _clock(), time.time()
        lay = seg_layers(seq_rev, nxt_pref)
        r0_bwd, n_bwd = span()
        bwd_masks = valid_mask[r0_bwd:r0_bwd + n_bwd] if valid_mask is not None else None
        init_by_l: dict[int, dict | None] = {}
        if is_seg:
            caps = {
                l: _Capture(
                    arch, lay[l], lay[l], prec, dev, f"layer {l}", sums=sums,
                    experts_hout=(experts != "off"), layer_idx=l, width_map=wm_groups, experts_mode=experts,
                    row_masks=bwd_masks,
                )
                for l in seq_rev
            }
        else:
            l0 = seq_rev[0]
            init = loop_in(l0, min(later)) if later else carry_in(names[l0], k)
            init_by_l[l0] = init
            caps = {
                l0: _Capture(
                    arch, lay[l0], lay[l0], prec, dev, f"layer {l0}", init=init, sums=sums,
                    experts_hout=(experts != "off"), layer_idx=l0, width_map=wm_groups, experts_mode=experts,
                    row_masks=bwd_masks,
                )
            }
        w1 = time.time()
        src = X(c) if c else None
        gin = G(st["gpar"])
        need_gout = c > min_bwd_layer
        gout = G(1 - st["gpar"], create=True) if need_gout else None
        fins = {l: _FiniteRows(f"backward {f'layer {l}' if is_seg else ltag} row {{i}}: non-finite input gradient") for l in seq_rev}
        r0, n = span()

        def _run_bwd_pass(run_caps: dict[int, _Capture], *, write_gout, record_fins: bool) -> None:
            if is_seg:
                grad_win = _seg_grad_window(arch, top - c + 1, S, dev)
                sub_wins = [(w0_l, min(top + 1, w0_l + grad_win)) for w0_l in range(c, top + 1, grad_win)]

                def _seg_row(i, xg):
                    x, g = xg
                    r = span()[0] + i
                    ckpts = [x]
                    if len(sub_wins) > 1:
                        x_run = x
                        with torch.no_grad():
                            for w_lo, w_hi in sub_wins[:-1]:
                                for l in range(w_lo, w_hi):
                                    x_run = arch.run_layer(lay[l], l, x_run, ids[r:r + 1]).contiguous()
                                ckpts.append(x_run)
                        del x_run
                    for w_idx in range(len(sub_wins) - 1, -1, -1):
                        w_lo, w_hi = sub_wins[w_idx]
                        x_cur, ckpts[w_idx] = ckpts[w_idx], None
                        pairs = []
                        for l in range(w_lo, w_hi):
                            xl = x_cur.detach().requires_grad_(True)
                            if l in run_caps:
                                run_caps[l].set_row(i)
                            with torch.enable_grad():
                                y = arch.run_layer(lay[l], l, xl, ids[r:r + 1])
                            pairs.append((l, xl, y))
                            if l + 1 < w_hi:
                                x_cur = y.detach().contiguous()
                        del x_cur
                        while pairs:
                            l, xl, y = pairs.pop()
                            y.backward(g)
                            del y
                            g = xl.grad.contiguous()
                            if record_fins:
                                fins[l].add(i, g)
                            if l in run_caps:
                                run_caps[l].row_done(i)
                            del xl
                    return g

                with arch.ple_cache(range(c, top + 1), ids[r0:r0 + n]):
                    _run_rows(zip(inputs(src, c), gin.rows(dev)), _seg_row,
                              lambda i, g: write_gout.put(i, g) if write_gout is not None else None,
                              1, lambda: row_guard(f"backward {ltag}"))
            else:
                l0 = seq_rev[0]
                layer0, cap0 = lay[l0], run_caps[l0]

                def _one_fwd(i, xd):
                    x, dn = xd
                    r = span()[0] + i
                    x = x.detach().requires_grad_(True)
                    cap0.set_row(i)
                    with torch.enable_grad():
                        y = arch.run_layer(layer0, l0, x, ids[r:r + 1], **app_kw(top))
                    return [x, y, dn]

                def _one_back(i, r):
                    r[1].backward(r[2])
                    r[1] = r[2] = None

                def _one_done(i, r):
                    x = r[0]
                    if record_fins:
                        fins[l0].add(i, x.grad)
                    if write_gout is not None:
                        write_gout.put(i, x.grad)
                    cap0.row_done(i)
                    r.clear()

                with arch.ple_cache([l0], ids[r0:r0 + n]):
                    _run_rows(zip(inputs(src, top), gin.rows(dev)), _one_fwd, _one_done, row_threads,
                              lambda: row_guard(f"backward {ltag}"), back=_one_back)

        _run_bwd_pass(caps, write_gout=gout, record_fins=True)
        for f in fins.values():
            f.check()
        if sums != "ieee":
            bad_by_l = {l: set(bad) for l in seq_rev if (bad := caps[l].non_psd_dense(tol=1e-3))}
            if bad_by_l:
                log(f"hout: layer-end is_gram_psd tripped on { {l: sorted(ns) for l, ns in bad_by_l.items()} }; "
                    f"recomputing tripped linear(s) in exact FP64")
                for l_c, cap_l in caps.items():
                    cap_l._detach()
                    for bn in bad_by_l.get(l_c, ()):
                        cap_l.dense.pop(bn, None)
                    for n_k, t_v in list(cap_l.dense.items()):
                        if t_v.device.type != "cpu":
                            cap_l.dense[n_k] = t_v.cpu()
                free()
                fb_caps = {
                    l: _Capture(
                        arch, lay[l], lay[l], prec, dev, f"layer {l} (fp64 fallback)",
                        init=init_by_l.get(l), sums="ieee", experts_hout=False,
                        only_names=bad_by_l.get(l, set()), fp64_gram=True,
                        row_masks=bwd_masks,
                    )
                    for l in seq_rev
                }
                _run_bwd_pass(fb_caps, write_gout=None, record_fins=False)
                from fitq.convert.syrk import _symmetrize_inplace, is_gram_psd
                for l, bad_names in bad_by_l.items():
                    fb_caps[l]._detach()
                    for bn in bad_names:
                        H64 = _symmetrize_inplace(fb_caps[l].dense.pop(bn))
                        H32 = H64.float()
                        caps[l].dense[bn] = (H32 if is_gram_psd(H32, tol=1e-3, symmetric=True) else H64).cpu()
                        del H32, H64
                del fb_caps
                free()
        w2 = time.time()
        for fh in (gout, gin, src):
            if fh is not None:
                fh.close()
        w3 = time.time()
        p, was_last = None, last_chunk()
        for l in seq_rev:
            cap_l = caps.pop(l)
            res = cap_l.result() if (is_seg or (was_last and first_app)) else cap_l.state()
            p = (store(names[l], res, k) if (is_seg or (was_last and first_app)) else
                 loop_out(l, top, res) if not first_app else carry_out(names[l], k, res))
            del res
        if c <= min_bwd_layer and min_bwd_layer > 0 and (is_seg or was_last):
            for l_skip in range(min_bwd_layer):
                p = store(names[l_skip], {"dense": {}}, k)
        w4 = time.time()
        lay.clear()
        del src, gin, gout
        free()
        nxt = _next_hout_step(
            HoutPhase.BWD, cur_next=top, gpar=st["gpar"], draw=k, chunk=st["chunk"],
            A=L if is_seg else A, K=K, nchunks=nchunks, mtp=mtp, seg_start=c if is_seg else None,
            ce_acc=st["ce_acc"], ce_mtp_acc=st["ce_mtp_acc"], min_bwd_layer=min_bwd_layer,
        )
        tag_c = "" if is_seg else ctag()
        done_step("bwd", ts, **nxt)
        if is_seg or (was_last and first_app):
            for l in seq_rev:
                drop_acc(names[l], k)
            if c <= min_bwd_layer and min_bwd_layer > 0:
                for l_skip in range(min_bwd_layer):
                    drop_acc(names[l_skip], k)
        if later:
            loop_drop(seq_rev[0], min(later))
        if c and k == K - 1:
            (wdir / f"x{c:03d}.bin").unlink(missing_ok=True)
            if c <= min_bwd_layer and min_bwd_layer > 0:
                for l_skip in range(1, min_bwd_layer):
                    (wdir / f"x{l_skip:03d}.bin").unlink(missing_ok=True)
        if not is_seg and nxt.get("phase") == "fwd":
            for f in ("g0.bin", "g1.bin"):
                (gdir / f).unlink(missing_ok=True)
            old = f"c{st['chunk'] - 2}_"
            for n_c in [n_c for n_c in st["carry"] if n_c.startswith(old)]:
                (work / "carry" / n_c).unlink(missing_ok=True)
                st["carry"].pop(n_c)
            _atomic_json(st_p, st)
        bwd_prog.record(st["secs"]["bwd"][-1])
        bwd_stat = bwd_prog.format_status()
        log(f"hout: backward {ltag}{dtag}{tag_c} {st['secs']['bwd'][-1]:.0f}s (layer read {w1 - w0:.1f}s, rows "
            f"{w2 - w1:.1f}s, files closed {w3 - w2:.1f}s, statistics + saved {w4 - w3:.1f}s"
            + (f"; {bwd_stat}" if bwd_stat else "") + f") -> {p}")

    def _step_head_or_mtp(is_mtp: bool) -> None:
        kind = "mtp" if is_mtp else "head"
        guard(kind, "MTP statistics" if is_mtp else "head gradient")
        ts, k = _clock(), st["draw"]
        dtag = f" (label draw {k + 1}/{K})" if K > 1 else ""
        W, src, (r0, n_c) = arch.head_weight().to(dev, arch.dtype), X(A), span()
        acc_key, ce_key, draws_key = ("ce_mtp_acc", "ce_mtp", "ce_mtp_draws") if is_mtp else ("ce_acc", "ce", "ce_draws")
        ce = st[acc_key][k] if st["chunk"] else 0.0
        mtp_init = carry_in("mtp.pt", k) if is_mtp else None
        mtp_masks = (
            (valid_mask[r0:r0 + n_c, :-1] & valid_mask[r0:r0 + n_c, 1:])
            if (is_mtp and valid_mask is not None and S > 1)
            else (valid_mask[r0:r0 + n_c] if (is_mtp and valid_mask is not None) else None)
        )
        if is_mtp:
            m = arch.build_mtp()
            _set_experts(arch, arch.mtp_layer(m), experts)
            cap = _Capture(arch, m, arch.mtp_layer(m), prec, dev, "MTP", init=mtp_init,
                           sums=sums, experts_hout=(experts != "off"), layer_idx=-1,
                           width_map=None, experts_mode=experts, row_masks=mtp_masks)
            g0, fin = None, _FiniteRows("MTP row {i}: non-finite gradient")
        else:
            m = cap = None
            g0, fin = G(0, create=True), _FiniteRows("head row {i}: non-finite gradient at the head's input")
        for i, h in enumerate(state_rows(A) if compact_history else src.rows(dev)):
            row_guard("MTP statistics" if is_mtp else "head gradient")
            if is_mtp:
                with torch.no_grad():
                    x = arch.mtp_input(h)
                x.requires_grad_(True)
                cap.set_row(i)
                with torch.enable_grad():
                    logits = arch.logits(arch.run_mtp(m, x, ids[r0 + i:r0 + i + 1]), W)[0]
                row_vm = mtp_masks[i] if mtp_masks is not None else None
                grad, c_val = sampled_grad(logits, seed * SEED_MUL + row0 + r0 + i + MTP_SEED_ADD + k * LABEL_DRAW_ADD,
                                           valid_mask=row_vm)
            else:
                x = h.detach().requires_grad_(True)
                with torch.enable_grad():
                    logits = arch.logits(arch.final(x), W)[0]
                row_sc = None if posw is None else posw["sqrt"][r0 + i]
                if kl_scale is not None:
                    row_sc = kl_scale[r0 + i] if row_sc is None else (row_sc * kl_scale[r0 + i])
                row_vm = valid_mask[r0 + i] if valid_mask is not None else None
                grad, c_val = sampled_grad(logits, seed * SEED_MUL + row0 + r0 + i + k * LABEL_DRAW_ADD, row_sc,
                                           valid_mask=row_vm)
            ce += c_val
            logits.backward(grad)
            fin.add(r0 + i, x.grad)
            if is_mtp:
                cap.row_done(i)
            else:
                g0.put(i, x.grad)
            del h, x, logits, grad
        fin.check()
        if is_mtp and sums != "ieee":
            bad_mtp = set(cap.non_psd_dense(tol=1e-3))
            if bad_mtp:
                log(f"hout: MTP layer-end is_gram_psd tripped on {sorted(bad_mtp)}; recomputing in exact FP64")
                cap._detach()
                fb_cap = _Capture(arch, m, arch.mtp_layer(m), prec, dev, "MTP (fp64 fallback)", init=mtp_init,
                                  sums="ieee", experts_hout=False, only_names=bad_mtp, fp64_gram=True,
                                  row_masks=mtp_masks)
                for i, h in enumerate(state_rows(A) if compact_history else src.rows(dev)):
                    row_guard("MTP statistics (fp64 fallback)")
                    with torch.no_grad():
                        x = arch.mtp_input(h)
                    x.requires_grad_(True)
                    fb_cap.set_row(i)
                    with torch.enable_grad():
                        logits = arch.logits(arch.run_mtp(m, x, ids[r0 + i:r0 + i + 1]), W)[0]
                    row_vm = mtp_masks[i] if mtp_masks is not None else None
                    grad, _ = sampled_grad(logits, seed * SEED_MUL + row0 + r0 + i + MTP_SEED_ADD + k * LABEL_DRAW_ADD,
                                           valid_mask=row_vm)
                    logits.backward(grad)
                    del h, x, logits, grad
                fb_cap._detach()
                from fitq.convert.syrk import is_gram_psd
                for bn in bad_mtp:
                    H64 = fb_cap.dense[bn]
                    H32 = H64.float()
                    cap.dense[bn] = H32 if is_gram_psd(H32, tol=1e-3, symmetric=True) else H64
                del fb_cap
        p = (store("mtp.pt", cap.result(), k) if last_chunk() else carry_out("mtp.pt", k, cap.state())) if is_mtp else None
        if g0 is not None:
            g0.close()
        src.close()
        del m, cap, W, src, g0
        free()
        if valid_mask is not None:
            denom = max(1, int((valid_mask[:, :-1] & valid_mask[:, 1:]).sum().item()) if (is_mtp and S > 1) else int(valid_mask.sum().item()))
        else:
            denom = N * (S - 1 if is_mtp else S)
        ce_upd = ({ce_key: ce / denom, draws_key: st[draws_key][:k] + [ce / denom]} if last_chunk() else
                  {acc_key: st[acc_key][:k] + [ce] + st[acc_key][k + 1:]})
        done_step(kind, ts, **_next_hout_step(
            HoutPhase.MTP if is_mtp else HoutPhase.HEAD, cur_next=A, gpar=st["gpar"], draw=k,
            chunk=st["chunk"], A=A, K=K, nchunks=nchunks, mtp=mtp,
        ), **ce_upd)
        if is_mtp and last_chunk():
            drop_acc("mtp.pt", k)
        if (is_mtp or not mtp) and k == K - 1:
            (wdir / f"x{A:03d}.bin").unlink(missing_ok=True)
        lbl = "MTP" if is_mtp else "head"
        ce_msg = f", mean CE of {'its ' if is_mtp else 'the '}sampled labels {st[ce_key]:.4f}" if last_chunk() else ""
        log(f"hout: {lbl}{dtag}{ctag()} {st['secs'][kind][-1]:.0f}s{ce_msg}" + (f" -> {p}" if is_mtp else ""))

    if torch.device(dev).type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise HoutError("deterministic statistics need CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA "
                        "starts (the CLI sets it; a caller that starts CUDA itself must set it first)")
    det = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True, warn_only=bool(getattr(torch.version, "hip", None)))
    prec = _Ieee()
    reads = _LayerReads(arch)
    try:
        if _all_dense_skipped:
            log("hout: all dense linears skipped by role/width-map (--experts off, no MTP); writing empty layer records")
            for n_f in all_files:
                save(n_f, {"dense": {}}, async_ok=False)
            st["phase"] = HoutPhase.FINAL.value
            st["next"] = -1
            _atomic_json(st_p, st)
        else:
            while st["phase"] in ("fwd", "head", "mtp", "bwd"):
                while st["phase"] == "fwd":
                    _step_fwd()
                while st["phase"] in ("head", "mtp", "bwd"):
                    if st["phase"] == "head":
                        _step_head_or_mtp(False)
                    if st["phase"] == "mtp":
                        _step_head_or_mtp(True)
                    while st["phase"] == "bwd":
                        _step_bwd()

        if _drain_saves(0):
            _atomic_json(st_p, st)

        if st["phase"] == "final":
            files = {}
            for n in all_files:
                if not (out / n).exists() or n not in st["files"]:
                    raise HoutError(f"{out / n}: statistics file missing")
                files[n] = st["files"][n]
            man = dict(builder=BUILDER, version=VERSION, model=sig["model"], text=sig["text"], rows=N, seq_len=S,
                       seed=seed, rows_sha256=rows_sha, files=files, commit=commit, row0=row0,
                       commits=sorted({j["commit"] for j in st["jobs"]}), seconds=st["secs"],
                       jobs=st["jobs"], code_sha256=sig["code_sha256"], ce_sampled=st["ce"], ce_sampled_mtp=st["ce_mtp"],
                       labels={"trunk": f"row r: torch.multinomial over the head's softmax [S, V], generator seed seed * {SEED_MUL} + r",
                               "mtp": (f"row r: torch.multinomial over the MTP's own softmax [S-1, V], generator seed seed * {SEED_MUL} + r + {MTP_SEED_ADD}") if mtp else None},
                       arithmetic="model in its dtype; every fp32 matmul / convolution IEEE (no TF32): dense and expert sums IEEE fp32; deterministic algorithms",
                       signature=sig)
            if posw is not None:
                man["position_weights"] = sig["position_weights"]
            if kl_scale is not None:
                man["kl_mask_sha256"] = sig["kl_mask_sha256"]
            if valid_mask is not None:
                man["valid_mask_sha256"] = sig["valid_mask_sha256"]
            if wm_sha is not None:
                man["width_map_sha256"] = wm_sha
            if arith:
                man["arith"] = arith
                if "experts" in arith:
                    man["arithmetic"] += (
                        "; routed experts output statistics omitted (--experts off; dense layers only)"
                        if arith["experts"] == "off" else
                        "; routed experts as ONE grouped computation (experts_grouped_forward: grouped GEMMs, "
                        + ("a token's expert outputs added in the model dtype in the loop's order)"
                           if arith["experts"] == "grouped_seq" else "a token's expert outputs summed in fp32)"))
                if "sums" in arith:
                    man["arithmetic"] += f"; statistics' products and sums on the tensor cores ({arith['sums']}: bf16 GEMMs with fp32 accumulation, _gram_add)"
                fast = {k: v for k, v in arith.items() if k not in ("experts", "sums")}
                if fast:
                    man["arithmetic"] += f"; fast DeltaNet kernels {fast}"
            if K > 1:
                d0 = f"; draws k = 0..{K - 1}: + k * {LABEL_DRAW_ADD} (draw 0 = the single-draw labels); every statistic is the mean over the {K} draws"
                man.update(labels_k=K, ce_sampled=sum(st["ce_draws"]) / K, ce_sampled_draws=st["ce_draws"],
                           ce_sampled_mtp=sum(st["ce_mtp_draws"]) / K if mtp else None,
                           ce_sampled_mtp_draws=st["ce_mtp_draws"] if mtp else None,
                           labels={kk: v + d0 if v else v for kk, v in man["labels"].items()},
                           arithmetic=man["arithmetic"] + f"; mean over {K} label draws: the per-draw fp32 sums added in draw order in fp32, divided by {K} (gsum / n / ntok: equal in every draw)")
            if nchunks > 1:
                man["row_chunk"] = C
            if SEG > 1:
                man["segment"] = SEG
            _atomic_json(man_p, man)
            if not man_p.is_file() or any(not (out / n).is_file() for n in all_files):
                raise HoutError(f"{out}: post-write manifest verification failed; work dir {work} retained")
            if keep_work:
                log(f"hout: done -> {man_p} (work dir {work} kept via --keep-work)")
            else:
                for p_u in ([wdir / f"x{k:03d}.bin" for k in range(A + 1)] + [gdir / "g0.bin", gdir / "g1.bin", work / "state.json"]
                            + list(work.glob("acc*"))):
                    p_u.unlink(missing_ok=True)
                for sub in ("carry", "loop"):
                    if (work / sub).exists():
                        shutil.rmtree(work / sub)
                for d in (gdir, wdir, work):
                    if d.exists() and not any(d.iterdir()):
                        d.rmdir()
                log(f"hout: done -> {man_p}")
    except Budget:
        if _drain_saves(0):
            _atomic_json(st_p, st)
        raise
    finally:
        try:
            _drain_saves(0)
        finally:
            save_pool.shutdown(wait=True)
            reads.close()
            prec.restore()
            torch.use_deterministic_algorithms(det[0], warn_only=det[1])
            free_cuda_mem(torch.device(dev))
    return out


def chunk_plan(a, arch, n_rows: int, seq_len: int, log=print) -> tuple[int | None, Path | None]:
    """Resolve ``(--row-chunk, --chunk-mem-gib, --chunk-dir)`` -> ``(rows_per_chunk, chunk_dir)``."""
    return _hout_plan_chunk_plan(
        a, arch, n_rows, seq_len, log=log,
        mem_available_fn=_mem_available, segment_plan_fn=segment_plan,
    )


def main(argv=None) -> int:
    old_threads = torch.get_num_threads()
    try:
        return _main_impl(argv)
    finally:
        torch.set_num_threads(old_threads)


def _main_impl(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, help="model settings file (default: matched by model_type)")
    p.add_argument("--text", default=None, help="sampletext text dir (tokens.pt + manifest.json)")
    p.add_argument("--text-legacy", default=None, help="REFERENCE: bare int64 [rows, S] token file")
    p.add_argument("--sampletext-root", default=None, help="directory containing sampletext package")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=None, help="first N rows of the text (default all)")
    p.add_argument("--row-len", type=int, default=None, help="required calibration row length (tokens)")
    p.add_argument("--seed", type=int, default=0, help="label sampling seed")
    p.add_argument("--hout-labels", type=int, default=1, help="K label draws per position (default 1)")
    p.add_argument("--work", default=None, help="work dir (default OUT/work)")
    p.add_argument("--max-minutes", type=float, default=45.0, help="job budget in minutes; 0 = unlimited; exit 3 at budget")
    p.add_argument("--mem-divisor", type=int, default=1, help="divide auto row-chunk memory budget by N (multi-GPU shards)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--row-threads", type=int, default=1, help="processor threads issuing a layer step's rows (default 1)")
    p.add_argument("--row-chunk", default="auto", help="rows per chunk: int >= 1, 'auto' (default), or 'off'")
    p.add_argument("--chunk-mem-gib", type=float, default=None, help="host memory budget (GiB) per row chunk")
    p.add_argument("--chunk-dir", default=None, help="directory for chunk hidden-state/gradient files (default /dev/shm)")
    p.add_argument("--experts", choices=("off", "on", "loop", "grouped_seq"), default="off", help="routed-expert H_out mode")
    p.add_argument("--segment", default="1", help="layers per step: positive integer N or 'auto'")
    p.add_argument("--keep-draws", action="store_true", help="--hout-labels K > 1: also keep per-draw statistics")
    p.add_argument("--keep-work", action="store_true", help="retain temporary work files after verified completion")
    p.add_argument("--grad-dir", default=None, help="optional directory override for gradient files g0.bin / g1.bin")
    p.add_argument("--sums", choices=SUM_MODES, default="ieee", help="statistics product/sum arithmetic: ieee | bf16 | split")
    p.add_argument("--block", default=None, help="K/N: build only row block K of N (0-based)")
    p.add_argument("--row-range", default=None, help="r0:r1: build only half-open row slice [r0, r1)")
    p.add_argument("--merge", nargs="+", default=None, help="block dirs (in block order) to sum into --out")
    p.add_argument("--follow", action="store_true", help="with --merge: merge while blocks are still building")
    p.add_argument("--consume", action="store_true", default=None, help="with --follow: stub merged block files once verified")
    p.add_argument("--block-work", nargs="+", default=None, help="with --follow: block work dirs (default <block>/work)")
    p.add_argument("--merge-procs", type=int, default=4, help="with --merge: parallel merge worker processes (default 4)")
    p.add_argument("--poll-sec", type=float, default=60.0)
    p.add_argument("--stop-file", default=None, help="with --follow: stop cleanly when this file exists")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"], help="within-layer MoE expert CPU offload")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N", help="experts per GPU transfer chunk")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"],
                   help="how offloaded routed experts are held in host RAM: auto (default — mmap on POSIX when supported) | mmap | copy")
    p.add_argument("--kl-mask", choices=("auto", "off"), default="auto", help="assistant-only Fisher gradient masking: auto (default) | off")
    p.add_argument("--width-map", default=None, metavar="FILE", help="width-map JSON; skips H_out hooks on linears pinned to exact/plain8/plain6")
    a = p.parse_args(argv)
    if a.offload_expert_chunk is not None and a.offload_expert_chunk < 1:
        p.error(f"--offload-expert-chunk {a.offload_expert_chunk}: must be >= 1")
    if a.experts == "on":
        a.experts = "loop"
    if a.hout_labels < 1:
        p.error(f"--hout-labels {a.hout_labels}: must be >= 1")
    t0 = _clock()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # before CUDA starts: deterministic cuBLAS
    torch.set_num_threads(a.threads)

    def log(m):
        print(f"[{_clock() - t0:7.1f}s] {m}", flush=True)

    from fitq.convert.arch import load_arch
    from fitq.convert.runtime.version import sampletext_root
    a.sampletext_root = sampletext_root(a.sampletext_root)   # given, else deployed / installed fitq.text package
    if a.sampletext_root is None and a.text is not None:
        from fitq.site import SiteError, value
        try:
            a.sampletext_root = value("roots", "sampletext_pkg")
        except SiteError:
            a.sampletext_root = None
    ids, text = text_rows(a.text, a.text_legacy, a.model, a.rows, a.sampletext_root, a.row_len)
    kl_mask, kl_src = (_load_or_infer_kl_mask(a.text, ids, model_dir=a.model) if a.kl_mask == "auto" else (None, "off"))
    valid_mask = load_valid_mask(a.text, ids, text) if a.text is not None else None
    if valid_mask is not None and bool(valid_mask.all().item()):
        valid_mask = None

    max_min = None if (a.max_minutes is None or a.max_minutes <= 0) else a.max_minutes
    if a.merge:
        merge_row0 = 0
        if a.block:
            raise HoutError("--block cannot be combined with --merge; use --row-range r0:r1 for partial wave merges")
        if a.row_range:
            parts = str(a.row_range).split(":")
            if len(parts) != 2:
                raise HoutError(f"--row-range {a.row_range!r}: expected r0:r1 (half-open 0-based row slice)")
            try:
                merge_row0, merge_r1 = int(parts[0]), int(parts[1])
            except ValueError:
                raise HoutError(f"--row-range {a.row_range!r}: r0 and r1 must be integers") from None
            if not 0 <= merge_row0 < merge_r1 <= ids.shape[0]:
                raise HoutError(f"--row-range {a.row_range}: must satisfy 0 <= r0 < r1 <= {ids.shape[0]} rows")
            ids = ids[merge_row0:merge_r1].contiguous()
            kl_mask = kl_mask[merge_row0:merge_r1].contiguous() if kl_mask is not None else None
            valid_mask = valid_mask[merge_row0:merge_r1].contiguous() if valid_mask is not None else None
        if a.follow:
            consume = bool(a.consume) if a.consume is not None else (not a.keep_work)
            try:
                merge_follow([Path(x) for x in a.merge], a.out, ids, text, a.seed, log, labels=a.hout_labels,
                             works=a.block_work, consume=consume, poll_sec=a.poll_sec, budget_min=max_min,
                             stop_file=a.stop_file, procs=a.merge_procs, kl_mask=kl_mask, valid_mask=valid_mask,
                             row0=merge_row0)
            except Budget as e:
                log(str(e))
                return 3
            return 0   # finished, or stopped by the stop file (no manifest yet: rerun)
        if a.consume or a.block_work:
            p.error("--consume / --block-work need --merge --follow")
        merge([Path(x) for x in a.merge], a.out, ids, text, a.seed, log, labels=a.hout_labels, procs=a.merge_procs,
              kl_mask=kl_mask, valid_mask=valid_mask, row0=merge_row0)
        return 0
    if a.follow or a.consume or a.block_work:
        p.error("--follow / --consume / --block-work need --merge")
    row0 = 0
    if a.block and a.row_range:
        raise HoutError("--block and --row-range are exclusive")
    if a.block or a.row_range:
        if a.block:
            k, nb = (int(x) for x in a.block.split("/"))
            if not 0 <= k < nb <= ids.shape[0]:
                raise HoutError(f"--block {a.block}: K must be in 0..N-1 and N <= {ids.shape[0]} rows")
            row0, r1 = k * ids.shape[0] // nb, (k + 1) * ids.shape[0] // nb
        else:
            parts = str(a.row_range).split(":")
            if len(parts) != 2:
                raise HoutError(f"--row-range {a.row_range!r}: expected r0:r1 (half-open 0-based row slice)")
            try:
                row0, r1 = int(parts[0]), int(parts[1])
            except ValueError:
                raise HoutError(f"--row-range {a.row_range!r}: r0 and r1 must be integers") from None
            if not 0 <= row0 < r1 <= ids.shape[0]:
                raise HoutError(f"--row-range {a.row_range}: must satisfy 0 <= r0 < r1 <= {ids.shape[0]} rows")
        ids = ids[row0:r1].contiguous()
        kl_mask = kl_mask[row0:r1].contiguous() if kl_mask is not None else None
        valid_mask = valid_mask[row0:r1].contiguous() if valid_mask is not None else None
        text = dict(text, rows=int(ids.shape[0]), base_ids_sha256=ids_sha256(ids))
    arch = load_arch(a.model, a.device, settings=a.model_settings,
                     offload_experts=a.offload_experts, offload_expert_chunk=a.offload_expert_chunk,
                     expert_source=a.expert_source, tap_chunk=0)
    from fitq.budget.memory import estimate_hout_segment_terms, hout_offload_vram_headroom_bytes
    _, _hout_acc_b, _max_g = estimate_hout_segment_terms(arch, blk=BLK, experts=str(a.experts))
    arch.offload_vram_headroom_bytes = hout_offload_vram_headroom_bytes(
        hout_acc_bytes=_hout_acc_b, max_gram_dim=_max_g,
    )
    arch.offload_log = log
    log(f"hout: {arch.model_type} {arch.n_layers} layers, text {text['text_id']} rows {text['rows']}x{ids.shape[1]}, "
        f"seed {a.seed}{f', rows from {row0}' if row0 else ''}{f', {a.hout_labels} label draws' if a.hout_labels > 1 else ''}"
        f"{f', kl_mask={kl_src}' if kl_mask is not None else ''}"
        f"{f', valid_mask={100.0 * float(valid_mask.float().mean().item()):.1f}%' if valid_mask is not None else ''} -> {a.out}")
    budget = None if max_min is None else max_min - (_clock() - t0) / 60.0
    from fitq.convert.runtime.ux import reap_stale_fitq_shm, shm_signal_guard

    reap_stale_fitq_shm()
    try:
        chunk, cdir = chunk_plan(a, arch, int(ids.shape[0]), int(ids.shape[1]), log)
        seg = segment_plan(a, arch, chunk, int(ids.shape[0]), log)
        with shm_signal_guard((cdir,) if (cdir is not None and cdir.name.startswith("fitq-")) else ()):
            build(arch, ids, a.out, a.seed, text, a.work, budget, log, row0=row0, labels=a.hout_labels,
                  row_threads=a.row_threads, experts=a.experts, row_chunk=chunk, chunk_dir=cdir, sums=a.sums,
                  segment=seg, grad_dir=a.grad_dir, keep_draws=a.keep_draws, keep_work=a.keep_work, kl_mask=kl_mask,
                  width_map=a.width_map, valid_mask=valid_mask)
    except Budget as e:
        log(str(e))
        return 3
    return 0


if __name__ == "__main__":
    from fitq.convert.runtime.stage_exit import run_stage_main

    run_stage_main(main)   # ensure a failed stage exits even if a worker thread is blocked
