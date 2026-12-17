# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Input statistics (H_in) of one decoder layer: dense linears (E[x x^T] per distinct input tensor) and routed experts
(EXL3 affinity weighting with the coverage blend).

Statistics are computed from BF16 activations of the unquantised model (non-sequential capture) and never cached across
runs.
"""
from __future__ import annotations

import hashlib
import io
import os
import queue
import shutil
import threading
import time
from enum import Enum
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


from fitq.convert.expert_upload import expert_to_device
from fitq.convert.runner import wide_fp64_to_host
from fitq.convert.runtime.compat import mm_f32


def _mm32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [N, in] @ w[out, in]^T with fp32 output (bf16 inputs: exact products, fp32 accumulation). Uses fused
    ``out_dtype=torch.float32`` on PyTorch >= 2.8 CUDA and cleanly falls back to ``mm(x.float(), w.T.float())`` on
    PyTorch < 2.8."""
    if x.dtype == torch.float32:
        return x @ w.T
    return mm_f32(x, w.T)


class HessianHooks:
    """Accumulates E[x x^T] for every distinct linear input of a layer. Linears consuming the same input tensor (q/k/v,
    gate/up, DeltaNet in_proj_*) share one Hessian keyed by the first linear's name ('leader').

    A linear shares the statistics of the previous linear of the same forward call if and only if it receives THE SAME
    TENSOR OBJECT (any modules: Flash-Next's self_attn.indexer.index_qk_proj leads q/k/v). Every input seen in a call
    is held alive until the next call starts (reset_call), so no address can be reused inside a call. Only the previous
    input is compared: a later linear reading an earlier tensor again keeps its own group with an identical Hessian,
    preserving deterministic groups and rotation keys. Holding inputs alive prevents a freed tensor's address from being
    reused by a later module inside the same forward call. Hard check: the leader map must be identical in every forward
    call."""

    def __init__(self, layer: nn.Module):
        self.lin = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        self.leader: dict[str, str] = {}
        self.H: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.n_tok: int = 0
        self._call_tok_3d: int = 0
        self._call_tok_2d: int = 0
        self._seen: list[tuple[torch.Tensor, str]] = []   # this call's inputs (held alive) and their leaders
        self._call: dict[str, str] = {}
        # --position-weights (fitq.convert.posw): sqrt of the per-token weights of the current call, flattened in the input's
        # row order [batch * seq]; None = unweighted (the decided recipe, unchanged arithmetic)
        self.w: torch.Tensor | None = None
        # Optional bool[B, S] (or [B*S]) valid-token mask for right-padded single-doc calibration; None = all valid
        self.valid_mask: torch.Tensor | None = None
        self.on = True   # False: a forward call the statistics must not see (the fused correction pass on x~)
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in self.lin.items()]

    def _resolve_valid_mask(self, x: torch.Tensor, X: torch.Tensor, name: str) -> torch.Tensor | None:
        if self.valid_mask is None:
            return None
        vm = self.valid_mask.reshape(-1).to(dtype=torch.bool)
        if vm.numel() == X.shape[0]:
            return vm
        k = X.shape[0] // max(vm.numel(), 1)
        if x.dim() >= 3 and x.shape[0] * x.shape[1] == vm.numel() and k * vm.numel() == X.shape[0]:
            return vm.repeat_interleave(k)
        # Sequence-compressed projections (e.g. DeepSeek-V4.1 indexer wk with stride-r pooling):
        # input is [B, S // r, D] while valid_mask has B * S tokens.
        r = vm.numel() // max(X.shape[0], 1)
        if x.dim() >= 3 and r > 1 and r * X.shape[0] == vm.numel() and x.shape[0] * x.shape[1] == X.shape[0]:
            return vm.reshape(X.shape[0], r).any(dim=-1)
        raise RuntimeError(f"HessianHooks: {name}: input {tuple(x.shape)}, {vm.numel()} valid_mask tokens")

    def _set(self, name: str, lead: str):
        if name in self._call or (name in self.leader and self.leader[name] != lead):
            raise RuntimeError(f"HessianHooks: {name}: leader {lead} differs from {self.leader.get(name)} of an "
                               f"earlier call, or the linear ran twice in one call: refused (statistics identity)")
        self._call[name] = lead
        self.leader[name] = lead

    def _hook(self, name):
        def f(mod, inp, out):
            if not self.on:
                return
            x = inp[0]
            if self.valid_mask is not None:
                n_act = int(self.valid_mask.reshape(-1).bool().sum().item())
                if x.dim() >= 3:
                    self._call_tok_3d = max(self._call_tok_3d, n_act)
                elif x.dim() == 2:
                    self._call_tok_2d = max(self._call_tok_2d, n_act)
            elif x.dim() >= 3:
                self._call_tok_3d = max(self._call_tok_3d, int(x.shape[0] * x.shape[1]))
            elif x.dim() == 2:
                self._call_tok_2d = max(self._call_tok_2d, int(x.shape[0]))
            if self._seen and self._seen[-1][0] is x:
                self._set(name, self._seen[-1][1])
                return
            self._seen.append((x, name))
            self._set(name, name)
            X = x.reshape(-1, x.shape[-1])
            vm = self._resolve_valid_mask(x, X, name)
            w = self.w
            if w is not None and w.numel() != X.shape[0]:
                # several rows per token in token-major order (an input [B, S, k, d] whose first two dims are the
                # call's rows and positions, e.g. hyper-connection streams): every row of token t weighs w_t
                k = X.shape[0] // max(w.numel(), 1)
                if x.dim() < 3 or x.shape[0] * x.shape[1] != w.numel() or k * w.numel() != X.shape[0]:
                    raise RuntimeError(f"HessianHooks: {name}: input {tuple(x.shape)}, {w.numel()} position "
                                       f"weights (a linear whose input is not rows of tokens)")
                w = w.repeat_interleave(k)
            if vm is not None:
                vm_dev = vm.to(X.device)
                X = X[vm_dev]
                if w is not None:
                    w = w[vm.to(w.device)]
                if X.shape[0] == 0:
                    if name not in self.H:
                        self.H[name] = torch.zeros((x.shape[-1], x.shape[-1]), dtype=torch.float64, device=x.device)
                        self.n[name] = 0
                    return
            if w is not None:
                X = X.float() * w.to(X.device, torch.float32)[:, None]
            from fitq.convert.syrk import syrk_gram

            h = syrk_gram(X)
            if name not in self.H:
                acc_dev = (
                    torch.device("cpu")
                    if wide_fp64_to_host(h.device, int(h.shape[0]), fp64_matrices=1)
                    else h.device
                )
                self.H[name] = torch.zeros(h.shape, dtype=torch.float64, device=acc_dev)
                self.n[name] = 0
            if self.H[name].device != h.device:
                self.H[name].add_(h.to(self.H[name].device))
            else:
                self.H[name].add_(h)
            del h
            self.n[name] += X.shape[0]

        return f

    def reset_call(self):
        if self._call and self.leader and set(self._call) != set(self.leader):
            raise RuntimeError(f"HessianHooks: linears seen differ between calls: {sorted(set(self.leader) ^ set(self._call))}")
        self.n_tok += self._call_tok_3d if self._call_tok_3d > 0 else self._call_tok_2d
        self._call_tok_3d = 0
        self._call_tok_2d = 0
        self._seen = []
        self._call = {}

    def total_tokens(self) -> int:
        return self.n_tok + (self._call_tok_3d if self._call_tok_3d > 0 else self._call_tok_2d)

    def remove(self):
        for h in self.handles:
            h.remove()
        self._seen = []          # the last call's held inputs

    def result(self) -> dict:
        from fitq.convert.syrk import is_gram_psd

        out_H = {}
        for k, v in self.H.items():
            h64 = v / max(1, self.n[k])
            h32 = h64.float()
            out_H[k] = (h32 if is_gram_psd(h32, 1e-3) else h64).cpu()
        return {"H": out_H, "leader": dict(self.leader), "n": dict(self.n), "n_tok": self.total_tokens()}


def merge_results(parts: list) -> dict:
    """HessianHooks results of several forwards of ONE weight set (a looped layer's applications, fitq.convert.families.inkling2), as
    one result: per linear, the token-weighted sum of its applications' statistics, i.e. E[x x^T] over every token
    that reached it. Linears keep a shared group (one leader, one Hessian) only where they shared their input in EVERY
    application and ran in the same applications (an application may group q/k/v that another feeds separately); the
    leader is the group's first linear in order of first appearance, which is also the result's linear order."""
    lins, S, C = [], {}, {}
    n_tok = 0
    for h in parts:
        n_tok += int(h.get("n_tok") or max(h.get("n", {}).values(), default=0))
        for name, ld in h["leader"].items():
            if name not in S:
                lins.append(name)
                S[name], C[name] = torch.zeros_like(h["H"][ld], dtype=torch.float64), 0
            S[name] += h["H"][ld].double() * h["n"][ld]
            C[name] += h["n"][ld]

    def together(m: str, n: str) -> bool:
        return all((m in h["leader"]) == (n in h["leader"])
                   and (n not in h["leader"] or h["leader"][m] == h["leader"][n]) for h in parts)

    leader: dict = {}
    for n in lins:
        leader[n] = next(m for m in lins if (m == n or (leader.get(m) == m and together(m, n))))
    leads = list(dict.fromkeys(leader.values()))
    from fitq.convert.syrk import is_gram_psd

    out_H = {}
    for k in leads:
        h64 = S[k] / C[k]
        h32 = h64.float()
        out_H[k] = h32 if is_gram_psd(h32, 1e-3) else h64
    return {"H": out_H, "leader": leader, "n": {k: C[k] for k in leads},
            "n_tok": n_tok}


class _StopForward(Exception):
    """Internal early-exit signal raised by UpstreamTap once all target leaders in a pass are captured (A3-A2)."""


class _TapState(str, Enum):
    IDLE = "idle"
    PASS_X = "x"
    PASS_XT = "xt"
    REMOVED = "removed"


class UpstreamTap:
    """--upstream-lambda / --upstream-rho (study option, off by default): the earlier layers' error at every distinct
    dense linear input of a layer. The ORIGINAL layer runs twice on the same rows: on the original model's hidden states
    x (pass 'x') and on the compressed model's x~ (pass 'xt'); per leader (HessianHooks' grouping, given) with
    eta = x~ - x at the linear's input:
        C = E[x eta^T],   N = E[eta eta^T]
    (eta in the activations' dtype, products accumulated in fp32 per call and fp64 across calls, as HessianHooks).
    The error is that of the earlier layers only (layer granularity: the layer's own linears are original in both
    passes). Used by layer.round_dense (Activation Denoising, arXiv 2610.07522, Thm 1, with eta the measured error)."""

    def __init__(self, layer: nn.Module, leader: dict, layer_t: nn.Module | None = None):
        """layer_t (--upstream-stages input): the module the 'xt' pass runs (the layer with its already rounded
        linears decoded in); None: `layer` itself (the layer's own linears original in both passes)"""
        self.leaders = sorted(set(leader.values()))
        self.handles = []
        for mod in (layer,) if layer_t is None or layer_t is layer else (layer, layer_t):
            lin = {n: m for n, m in mod.named_modules() if isinstance(m, nn.Linear)}
            missing = [n for n in self.leaders if n not in lin]
            if missing:
                raise RuntimeError(f"UpstreamTap: leaders {missing} are not linears of the layer")
            self.handles += [lin[n].register_forward_pre_hook(self._hook(n)) for n in self.leaders]
        self._state = _TapState.IDLE
        self._allow_stop = False
        self.X: dict[str, torch.Tensor] = {}
        self.C: dict[str, torch.Tensor] = {}
        self.N: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.valid_mask: torch.Tensor | None = None

    @property
    def mode(self) -> str | None:
        return None if self._state in (_TapState.IDLE, _TapState.REMOVED) else self._state.value

    def _hook(self, name):
        def f(mod, inp):
            x = inp[0]
            X = x.reshape(-1, x.shape[-1])
            if self.valid_mask is not None:
                vm = self.valid_mask.reshape(-1).to(dtype=torch.bool)
                if vm.numel() != X.shape[0]:
                    k = X.shape[0] // max(vm.numel(), 1)
                    if x.dim() >= 3 and x.shape[0] * x.shape[1] == vm.numel() and k * vm.numel() == X.shape[0]:
                        vm = vm.repeat_interleave(k)
                    else:
                        raise RuntimeError(f"UpstreamTap: {name}: input {tuple(x.shape)}, {vm.numel()} valid_mask tokens")
                X = X[vm.to(X.device)]
            if self._state == _TapState.PASS_X:
                if name in self.X:
                    raise RuntimeError(f"UpstreamTap: {name} ran twice in one call")
                self.X[name] = X
                if self._allow_stop and len(self.X) == len(self.leaders):
                    raise _StopForward()
                return
            if self._state != _TapState.PASS_XT:
                raise RuntimeError(f"UpstreamTap: {name} ran outside a pass (state={self._state.value!r})")
            X0 = self.X.pop(name)
            if X.shape[0] == 0:
                if self._allow_stop and not self.X:
                    raise _StopForward()
                return
            E = (X.float() - X0.float()).to(X.dtype)
            Et = E.T.contiguous()
            if name not in self.C:
                width = int(X.shape[1])
                acc_dev = torch.device("cpu") if wide_fp64_to_host(X.device, width, fp64_matrices=2) else X.device
                self.C[name] = torch.zeros((width, width), dtype=torch.float64, device=acc_dev)
                self.N[name] = torch.zeros_like(self.C[name])
                self.n[name] = 0
            # Transfer each FP32 product separately so accumulation stays FP64 in call order
            # without keeping two wide GPU products live simultaneously.
            c = _mm32(X0.T.contiguous(), Et)
            self.C[name].add_(c.to(self.C[name].device))
            del c
            nn_ = _mm32(Et, Et)
            self.N[name].add_(nn_.to(self.N[name].device))
            del nn_, Et, E, X0
            self.n[name] += X.shape[0]
            if self._allow_stop and not self.X:
                raise _StopForward()

        return f

    @torch.no_grad()
    def pair(self, run, x: torch.Tensor, xt: torch.Tensor, run_t=None):
        """run(x) = the original layer's forward on hidden states x; run_t (default run) = layer_t's on xt; x, xt: the
        same rows' original / compressed"""
        if self._state != _TapState.IDLE:
            raise RuntimeError(f"UpstreamTap.pair() in state {self._state.value!r} (expected 'idle')")
        self._state = _TapState.PASS_X
        self._allow_stop = True
        try:
            run(x)
        except _StopForward:
            pass
        except BaseException:
            self._state = _TapState.IDLE
            self.X.clear()
            raise
        finally:
            self._allow_stop = False
        self.second(run_t or run, xt)

    def first(self):
        """the next forward call is the 'x' pass (convert's capture runs it as its own base forward: one forward of
        the original layer on x serves the statistics and the correction, the same tensors as a separate pass)"""
        if self._state != _TapState.IDLE:
            raise RuntimeError(f"UpstreamTap.first() in state {self._state.value!r} (expected 'idle')")
        self._state = _TapState.PASS_X
        self._allow_stop = False

    @torch.no_grad()
    def second(self, run_t, xt: torch.Tensor):
        """after the 'x' pass: run_t(xt) = the 'xt' pass of the same rows"""
        if self._state != _TapState.PASS_X or sorted(self.X) != self.leaders:
            self._state = _TapState.IDLE if self._state != _TapState.REMOVED else _TapState.REMOVED
            seen = sorted(self.X)
            self.X.clear()
            raise RuntimeError(f"UpstreamTap: leaders seen {seen} != {self.leaders}")
        self._state = _TapState.PASS_XT
        self._allow_stop = True
        try:
            run_t(xt)
        except _StopForward:
            pass
        except BaseException:
            self.X.clear()
            raise
        finally:
            self._allow_stop = False
            self._state = _TapState.IDLE
        if self.X:
            left = sorted(self.X)
            self.X.clear()
            raise RuntimeError(f"UpstreamTap: leaders {left} not seen in the compressed pass")

    def remove(self):
        if self._state == _TapState.REMOVED:
            return
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.X.clear()
        self._state = _TapState.REMOVED

    def result(self) -> dict:
        return {k: {"C": (self.C[k] / max(1, self.n[k])).float().cpu(), "N": (self.N[k] / max(1, self.n[k])).float().cpu()}
                for k in self.C}


class ExpertRecorder:
    """Records the routed experts' input and routing of every forward call on the host. `counts` = routed tokens per
    expert so far; `stop_at` = N (coverage top-up): a call is recorded only while some expert has fewer than N.
    inputs=False (a layer that is only forwarded, `convert --layers`): the routing only, (None, idx, None) per call:
    counts, ntok and the coverage record are the same, no expert input is copied to the host.
    w (--position-weights, fitq.convert.posw): the per-token weights [tokens] of the next call(s), recorded as a 4th element
    of each recorded call (x, idx, weights, w); None (the decided recipe): 3-element calls, as before.
    spill (--capture-spill; OFF by default = None: the calls are a list on the host, as before): a new, empty directory;
    each recorded call is written there as one shard at once (SpilledCalls) and only the shard list stays on the host.
    per_call: every recorded call's routed tokens per expert (the coverage file's counts without reading the calls
    back: a spilled layer's base calls were re-read from the disk for them)."""

    def __init__(self, ex, inputs: bool = True, spill: Path | None = None):
        self.ex, self.calls = ex, ([] if spill is None else SpilledCalls(spill))
        self.w: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None
        E = ex.gate_up_proj.shape[0]
        self.counts, self.ntok, self.stop_at = torch.zeros(E, dtype=torch.long), 0, None
        self.per_call: list[torch.Tensor] = []
        self.on = True   # False: a forward call that is not recorded (the fused correction pass on x~)
        fwd = ex.forward

        def f(hidden_states, top_k_index, top_k_weights, *args, **kw):
            if self.on and (self.stop_at is None or int(self.counts.min()) < self.stop_at):
                hs_use, idx_use, wt_use, w_use = hidden_states, top_k_index, top_k_weights, self.w
                if self.valid_mask is not None:
                    vm = self.valid_mask.reshape(-1).to(dtype=torch.bool)
                    if vm.numel() != hidden_states.shape[0]:
                        raise RuntimeError(f"ExpertRecorder: {hidden_states.shape[0]} expert-input tokens, "
                                           f"{vm.numel()} valid_mask entries")
                    vm_dev = vm.to(hidden_states.device)
                    hs_use = hidden_states[vm_dev]
                    idx_use = top_k_index[vm_dev]
                    wt_use = top_k_weights[vm_dev]
                    if w_use is not None:
                        if w_use.numel() != hidden_states.shape[0]:
                            raise RuntimeError(f"ExpertRecorder: {hidden_states.shape[0]} expert-input tokens, "
                                               f"{w_use.numel()} position weights")
                        w_use = w_use[vm.to(w_use.device)]
                    if hs_use.shape[0] == 0:
                        return fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)
                idx = idx_use.detach().to(torch.int32).cpu()
                if not inputs:
                    call, src = (None, idx, None), (None, idx_use, None)
                elif w_use is None:
                    call = (hs_use.detach().cpu(), idx, wt_use.detach().cpu())
                    src = (hs_use, idx_use, wt_use)
                else:
                    if w_use.numel() != hs_use.shape[0]:
                        raise RuntimeError(f"ExpertRecorder: {hs_use.shape[0]} expert-input tokens, "
                                           f"{w_use.numel()} position weights")
                    call = (hs_use.detach().cpu(), idx, wt_use.detach().cpu(),
                            w_use.detach().to(torch.float32).cpu())
                    src = (hs_use, idx_use, wt_use, w_use)
                if isinstance(self.calls, SpilledCalls):
                    # a host copy of its own (a card's tensors): the shard is written behind the forward; an element
                    # that IS the caller's tensor (a CPU run) is written at once, before the caller can change it
                    self.calls.append(call, behind=not any(c is not None and c.data_ptr() == s.data_ptr()
                                                           for c, s in zip(call, src)))
                else:
                    self.calls.append(call)
                n_e = torch.bincount(idx.reshape(-1).long(), minlength=E)[:E]
                self.per_call.append(n_e)
                self.counts += n_e
                self.ntok += hs_use.shape[0]
            return fwd(hidden_states, top_k_index, top_k_weights, *args, **kw)

        self._fwd = fwd
        ex.forward = f

    def remove(self):
        self.ex.forward = self._fwd


SPILL_FORMAT = "fitq.calls-spill/2"   # the calls file (<transient>/capture/L###.calls.pt) as a shard index
#                                         (/1: sha256 per shard, read on every pass; /2: xxh3_128)


def _default_shard_digest_algo() -> str:
    try:
        import xxhash as _xx  # noqa: F401
        return "xxh3_128"
    except ImportError:
        return "blake2b_128"


def shard_digest(data, *, algo: str | None = None) -> str:
    """Fast 128-bit integrity digest for spilled capture shards.

    Uses ``xxhash.xxh3_128`` when ``xxhash`` is installed, or stdlib ``hashlib.blake2b(digest_size=16)``
    when ``xxhash`` is absent so conversion never fails late in ``convert`` on a missing optional package.
    """
    if algo == "blake2b_128":
        return hashlib.blake2b(data, digest_size=16).hexdigest()
    try:
        import xxhash
        return xxhash.xxh3_128_hexdigest(data)
    except ImportError:
        if algo == "xxh3_128":
            raise RuntimeError("spilled shard was indexed with xxh3_128 but 'xxhash' is not installed") from None
        return hashlib.blake2b(data, digest_size=16).hexdigest()


class _SpillState(str, Enum):
    OPEN = "open"
    FLUSHED = "flushed"
    FAILED = "failed"


_VERIFIED_SHARDS: dict[tuple[str, str, int, str, str], tuple[int, int, int, int]] = {}
_VERIFIED_SHARDS_MAX = 16384


class SpilledCalls:
    """--capture-spill: the recorded expert calls of one layer as shard files (one torch.save'd call tuple each, the
    same tensors, dtypes and strides the in-memory list holds) in `dir`, in call order. append() writes a shard and
    keeps only its entry (file, bytes, xxh3_128, element shapes / dtypes); iteration reads one shard at a time
    (concurrent large reads, fitq.convert.runtime.streamio.read_file), checks its size, check sum and shapes, and yields the call
    tuple (its tensors map the shard file: torch.load mmap): the same calls in the same order as the list, any number
    of passes (round_experts reads them once per tap chunk; streamio.calls_on loads them ahead of the tap).
    append(call, behind=True) (the recorder, for a call whose tensors are host copies of its own): the shard is
    serialised, written and hashed by a writer thread while the caller goes on (at most WRITE_AHEAD calls queued),
    in call order, the same bytes; `shards`, len(), iteration and write_index() first wait for every queued shard
    (flush: a writer error is raised there or by the next append)."""

    WRITE_AHEAD = 2

    def __init__(self, dir: Path, shards: list | None = None):
        self.dir = Path(dir)
        self._shards = [] if shards is None else shards
        self._n = len(self._shards)    # calls appended (queued ones included): the next shard's number
        self._q: queue.Queue | None = None
        self._th: threading.Thread | None = None
        self._err: BaseException | None = None
        self._state = _SpillState.OPEN
        self._verified: set[str] = set()

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        self.flush(raise_on_error=(et is None))

    @property
    def shards(self) -> list:
        self.flush()
        return self._shards

    def _write(self, name: str, call: tuple) -> None:
        from fitq.convert.runtime.atomic import atomic_write_bytes

        buf = io.BytesIO()
        torch.save(call, buf)
        data = buf.getbuffer()
        atomic_write_bytes(self.dir / name, data)
        alg = _default_shard_digest_algo()
        self._shards.append({"file": name, "bytes": data.nbytes, alg: shard_digest(data, algo=alg),
                             "parts": _parts(call)})
        del data, buf

    def _writer(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                if self._err is None:
                    self._write(*item)
            except BaseException as e:   # noqa: BLE001 - raised by flush / the next append
                self._err = e
                self._state = _SpillState.FAILED
            finally:
                self._q.task_done()

    def _raise(self) -> None:
        if self._err is not None:
            self._state = _SpillState.FAILED
            raise RuntimeError(f"{self.dir}: writing a spilled expert call failed") from self._err

    def append(self, call: tuple, behind: bool = False) -> None:
        self._raise()
        self._state = _SpillState.OPEN
        name = f"c{self._n:06d}.pt"
        self._n += 1
        if not behind:
            self.flush()
            self._write(name, call)
            return
        if self._th is None:
            self._q = queue.Queue(maxsize=self.WRITE_AHEAD)
            self._th = threading.Thread(target=self._writer, name="spillwriter", daemon=True)
            self._th.start()
        self._q.put((name, call))

    def flush(self, *, raise_on_error: bool = True) -> None:
        """every queued shard written and in the list (the writer thread ends; a later append starts another)"""
        if self._th is not None:
            self._q.put(None)
            self._th.join()
            self._q = self._th = None
        if self._err is not None:
            self._state = _SpillState.FAILED
            if raise_on_error:
                self._raise()
        else:
            self._state = _SpillState.FLUSHED

    def __len__(self) -> int:
        return len(self.shards)

    def __iter__(self):
        from fitq.convert.runtime.streamio import read_file
        scratch: list = []
        dir_key = str(self.dir.resolve())
        for s in self.shards:
            fname = s["file"]
            p = self.dir / fname
            alg = "blake2b_128" if "blake2b_128" in s else "xxh3_128"
            cache_key = (dir_key, fname, int(s["bytes"]), alg, str(s.get(alg, "")))
            st_info = p.stat()
            stat_sig = (st_info.st_ino, st_info.st_size, st_info.st_mtime_ns, st_info.st_ctime_ns)
            if _VERIFIED_SHARDS.get(cache_key) == stat_sig:
                self._verified.add(fname)
            elif fname in self._verified:
                self._verified.discard(fname)
            if fname not in self._verified:
                data = read_file(p, scratch)
                if len(data) != s["bytes"] or alg not in s or shard_digest(data, algo=alg) != s[alg]:
                    raise RuntimeError(f"{p}: spilled expert call differs from its index entry (size / {alg})")
                call = torch.load(io.BytesIO(data), weights_only=False)
                del data
                self._verified.add(fname)
                if len(_VERIFIED_SHARDS) >= _VERIFIED_SHARDS_MAX:
                    _VERIFIED_SHARDS.clear()
                _VERIFIED_SHARDS[cache_key] = stat_sig
            else:
                call = torch.load(p, mmap=True, weights_only=False)
            if _parts(call) != s["parts"]:
                raise RuntimeError(f"{p}: spilled expert call's shapes / dtypes differ from its index entry")
            yield call
            del call

    def write_index(self, p: Path) -> None:
        """the calls file p as this shard list's index (atomic; the shard directory named relative to p's)"""
        idx = {"format": SPILL_FORMAT, "dir": os.path.relpath(self.dir, p.parent), "calls": len(self.shards),
               "shards": self.shards}
        torch.save(idx, p.with_name(p.name + ".tmp"))
        os.replace(p.with_name(p.name + ".tmp"), p)


def _parts(call: tuple) -> list:
    return [None if t is None else [list(t.shape), str(t.dtype)] for t in call]


def load_calls(p: Path):
    """A calls file (<transient>/capture/L###.calls.pt): the list of recorded calls, or (--capture-spill) its shard
    index as a SpilledCalls over the same calls in the same order. A shard missing or of another size:
    FileNotFoundError (the layer was finished and its shards deleted after the index was read)."""
    obj = torch.load(p, weights_only=False)
    if not isinstance(obj, dict):
        return obj
    if obj.get("format") != SPILL_FORMAT:   # reject legacy or incompatible shard index formats
        raise RuntimeError(f"{p}: shard index format {obj.get('format')!r}, this converter reads {SPILL_FORMAT!r}")
    d = Path(p).parent / obj["dir"]
    for s in obj["shards"]:
        if (d / s["file"]).stat().st_size != s["bytes"]:
            raise FileNotFoundError(f"{d / s['file']}: {s['bytes']} bytes indexed, another size on disk")
    return SpilledCalls(d, obj["shards"])


def spill_dir(cap: Path, name: str) -> Path:
    """a new, empty shard directory of step `name` ('L###' / 'MTP') under the capture directory: a recapture (resumed
    lead) never writes into the shards an earlier index names (a card worker may be reading them)"""
    d = Path(cap) / f"{name}.spill.{os.getpid()}.{time.time_ns()}"
    d.mkdir(parents=True)
    return d


def drop_spill(cap: Path, name: str) -> None:
    """every shard directory of step `name` (the step is assembled; its calls file is deleted first)"""
    for d in Path(cap).glob(f"{name}.spill.*"):
        shutil.rmtree(d, ignore_errors=True)


def _gram(X: torch.Tensor) -> torch.Tensor:
    from fitq.convert.syrk import syrk_gram

    return syrk_gram(X, psd_tol=None)


def down_input(ex, x: torch.Tensor, e: int, *, w_gu: torch.Tensor | None = None) -> torch.Tensor:
    """a = act(gate_e x, up_e x) in the input's dtype (as the HF forward computes it; Qwen3.5 experts: no bias,
    gate rows first in gate_up_proj)."""
    w = w_gu if w_gu is not None else ex.gate_up_proj[e]
    if w.device != x.device:
        w = expert_to_device(w, x.device, non_blocking=True)
    gu = F.linear(x, expert_to_device(w, x.device))
    if hasattr(ex, "_apply_gate"):
        return ex._apply_gate(gu)
    g, u = gu.chunk(2, -1)
    return ex.act_fn(g) * u


class ExpertTap:
    """Expert Hessian ingredients over the recorded calls:
    Hall = E_t[x x^T], R_e = (1/N) sum_t g_te x x^T, Ad_e = E_t[a_e a_e^T], Rd_e = (1/N) sum_t g_te a_e a_e^T, gbar_e,
    n_e (routed tokens). subset: only these experts (memory: chunks of experts).
    Position weights (--position-weights, fitq.convert.posw; calls recorded with a 4th element pw [tokens]): every token's
    terms times pw_t (x, a scaled by sqrt(pw_t), g_te pw_t in R_e / Rd_e / gsum_e) and the means over sum_t pw_t; n_e
    stays the routed-token count. Calls without weights take the unchanged arithmetic; a mix is refused."""

    def __init__(self, ex, subset: list[int], *, cached_hall: torch.Tensor | None = None, device=None,
                 route_cache: dict | None = None):
        self.ex = ex
        self.ids = [int(e) for e in subset]
        self._route_cache = route_cache
        E, D = len(self.ids), ex.gate_up_proj.shape[2]
        gated = getattr(ex, "_experts_gated", True)
        I = ex.down_proj.shape[2] if hasattr(ex, "down_proj") else (ex.gate_up_proj.shape[1] // (2 if gated else 1))
        dev = torch.device(device) if device is not None else ex.gate_up_proj.device
        self.dev = dev
        self.R = torch.zeros(E, D, D, device=dev, dtype=torch.float64)
        self.Rd = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self.Ad = torch.zeros(E, I, I, device=dev, dtype=torch.float64)
        self._cached_hall = cached_hall
        self.Hall = None if cached_hall is not None else torch.zeros(D, D, device=dev, dtype=torch.float64)
        self.gsum = torch.zeros(E, device=dev, dtype=torch.float64)
        self.n = torch.zeros(E, device=dev, dtype=torch.long)
        self.N = 0
        self.Wsum = None      # sum of the position weights fed (None: unweighted calls)
        self._offloaded = (ex.gate_up_proj.device != dev)
        self._gu_sub: torch.Tensor | None = None
        self._gu_chunk = max(1, E)
        if self._offloaded and E > 0:
            single_gu_b = int(ex.gate_up_proj[0].numel()) * int(ex.gate_up_proj.element_size())
            chunk_budget = min(2 << 30, int(getattr(ex, "_offload_chunk_budget_bytes", 4 << 30)))
            explicit = getattr(ex, "_offload_expert_chunk", None)
            if explicit is not None and int(explicit) > 0:
                max_stage = max(1, int(explicit))
            else:
                max_stage = max(1, chunk_budget // max(1, single_gu_b))
            if E <= max_stage:
                self._gu_sub = expert_to_device(ex.gate_up_proj[self.ids], dev, non_blocking=True)
                self._gu_chunk = E
            else:
                self._gu_chunk = max(1, max_stage)

    def _route_groups(self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        """Group routed slots by expert in one stable sort + bincount (exact same per-expert token order as
        torch.where(top_k_index == e), 1 GPU->CPU sync instead of len(self.ids))."""
        K = top_k_index.shape[1]
        E_tot = self.ex.gate_up_proj.shape[0]
        flat = top_k_index.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E_tot).tolist()
        tok_all = torch.div(order, K, rounding_mode="floor")
        w_all = top_k_weights.reshape(-1)[order].float()
        offs = [0] * (E_tot + 1)
        acc = 0
        for e, c in enumerate(counts):
            acc += c
            offs[e + 1] = acc
        return tok_all, w_all, counts, offs

    def _route_groups_cached(self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, call_idx: int | None):
        if self._route_cache is None or call_idx is None:
            return self._route_groups(top_k_index, top_k_weights)
        cached = self._route_cache.get(call_idx)
        if cached is not None:
            tok_all, w_all, counts, offs = cached
            if tok_all.device != self.dev:
                tok_all = tok_all.to(self.dev, non_blocking=True)
                w_all = w_all.to(self.dev, non_blocking=True)
            return tok_all, w_all, counts, offs
        tok_all, w_all, counts, offs = self._route_groups(top_k_index, top_k_weights)
        # Keep routing indices on device while cache stays small (<= 128 MiB), else stage on CPU (still 0 GPU->CPU syncs on reuse).
        cur_bytes = sum(t[0].numel() * t[0].element_size() + t[1].numel() * t[1].element_size()
                        for t in self._route_cache.values() if t[0].device == self.dev)
        item_bytes = tok_all.numel() * tok_all.element_size() + w_all.numel() * w_all.element_size()
        if cur_bytes + item_bytes <= (128 << 20):
            self._route_cache[call_idx] = (tok_all, w_all, counts, offs)
        else:
            self._route_cache[call_idx] = (tok_all.cpu(), w_all.cpu(), counts, offs)
        return tok_all, w_all, counts, offs

    @torch.no_grad()
    def feed(self, x, top_k_index, top_k_weights, pw=None, *, call_idx: int | None = None, valid_mask: torch.Tensor | None = None):
        if valid_mask is not None:
            vm = valid_mask.reshape(-1).to(dtype=torch.bool)
            if vm.numel() != x.shape[0]:
                raise RuntimeError(f"ExpertTap: {x.shape[0]} tokens, {vm.numel()} valid_mask entries")
            vm_dev = vm.to(x.device)
            x = x[vm_dev]
            top_k_index = top_k_index[vm_dev]
            top_k_weights = top_k_weights[vm_dev]
            if pw is not None:
                pw = pw[vm.to(pw.device)]
            if x.shape[0] == 0:
                return
        if (pw is None) != (self.Wsum is None) and self.N:
            raise RuntimeError("ExpertTap: calls with and without position weights mixed")
        if pw is not None:
            return self._feed_w(x, top_k_index, top_k_weights, pw, call_idx=call_idx)
        self.N += x.shape[0]
        if self.Hall is not None:
            self.Hall.add_(_gram(x))
        tok_all, w_all, counts, offs = self._route_groups_cached(top_k_index, top_k_weights, call_idx)
        if not self._offloaded or self._gu_sub is not None:
            gu_sub = self._gu_sub
            for j, e in enumerate(self.ids):
                c = counts[e]
                if c:
                    s0 = offs[e]
                    tk = tok_all[s0:s0 + c]
                    w = w_all[s0:s0 + c]
                    sw = w.sqrt()[:, None]
                    self.R[j].add_(_gram(x[tk].float() * sw))
                    self.gsum[j] += w.sum().double()
                    self.n[j] += c
                a = down_input(self.ex, x, e, w_gu=(gu_sub[j] if gu_sub is not None else None))
                self.Ad[j].add_(_gram(a))
                if c:
                    self.Rd[j].add_(_gram(a[tk].float() * sw))
            return
        for j0 in range(0, len(self.ids), self._gu_chunk):
            j1 = min(len(self.ids), j0 + self._gu_chunk)
            gu_c = expert_to_device(self.ex.gate_up_proj[self.ids[j0:j1]], self.dev, non_blocking=True)
            for k, j in enumerate(range(j0, j1)):
                e = self.ids[j]
                c = counts[e]
                if c:
                    s0 = offs[e]
                    tk = tok_all[s0:s0 + c]
                    w = w_all[s0:s0 + c]
                    sw = w.sqrt()[:, None]
                    self.R[j].add_(_gram(x[tk].float() * sw))
                    self.gsum[j] += w.sum().double()
                    self.n[j] += c
                a = down_input(self.ex, x, e, w_gu=gu_c[k])
                self.Ad[j].add_(_gram(a))
                if c:
                    self.Rd[j].add_(_gram(a[tk].float() * sw))
            del gu_c

    def _feed_w(self, x, top_k_index, top_k_weights, pw, *, call_idx: int | None = None):
        if pw.numel() != x.shape[0]:
            raise RuntimeError(f"ExpertTap: {x.shape[0]} tokens, {pw.numel()} position weights")
        pw = pw.float()
        self.N += x.shape[0]
        self.Wsum = (self.Wsum or 0.0) + float(pw.double().sum())
        sp = pw.sqrt()[:, None]
        if self.Hall is not None:
            self.Hall.add_(_gram(x.float() * sp))
        tok_all, w_all, counts, offs = self._route_groups_cached(top_k_index, top_k_weights, call_idx)
        if not self._offloaded or self._gu_sub is not None:
            gu_sub = self._gu_sub
            for j, e in enumerate(self.ids):
                c = counts[e]
                if c:
                    s0 = offs[e]
                    tk = tok_all[s0:s0 + c]
                    w = w_all[s0:s0 + c] * pw[tk]
                    sw = w.sqrt()[:, None]
                    self.R[j].add_(_gram(x[tk].float() * sw))
                    self.gsum[j] += w.sum().double()
                    self.n[j] += c
                a = down_input(self.ex, x, e, w_gu=(gu_sub[j] if gu_sub is not None else None))
                self.Ad[j].add_(_gram(a.float() * sp))
                if c:
                    self.Rd[j].add_(_gram(a[tk].float() * sw))
            return
        for j0 in range(0, len(self.ids), self._gu_chunk):
            j1 = min(len(self.ids), j0 + self._gu_chunk)
            gu_c = expert_to_device(self.ex.gate_up_proj[self.ids[j0:j1]], self.dev, non_blocking=True)
            for k, j in enumerate(range(j0, j1)):
                e = self.ids[j]
                c = counts[e]
                if c:
                    s0 = offs[e]
                    tk = tok_all[s0:s0 + c]
                    w = w_all[s0:s0 + c] * pw[tk]
                    sw = w.sqrt()[:, None]
                    self.R[j].add_(_gram(x[tk].float() * sw))
                    self.gsum[j] += w.sum().double()
                    self.n[j] += c
                a = down_input(self.ex, x, e, w_gu=gu_c[k])
                self.Ad[j].add_(_gram(a.float() * sp))
                if c:
                    self.Rd[j].add_(_gram(a[tk].float() * sw))
            del gu_c

    def result(self, *, consume: bool = False) -> dict:
        self._gu_sub = None
        N = max(self.N, 1) if self.Wsum is None else self.Wsum
        if not consume:
            hall_out = self._cached_hall if self._cached_hall is not None else (self.Hall / N).float()
            return {"Hall": hall_out, "R": (self.R / N).float(), "Rd": (self.Rd / N).float(),
                    "Ad": (self.Ad / N).float(), "gbar": (self.gsum / N).float(), "n": self.n.cpu(), "ntok": self.N,
                    "experts": self.ids}
        if self._cached_hall is not None:
            hall_out = self._cached_hall
        else:
            hall_out = self.Hall.div_(N).float()
            self.Hall = None
        R_out = self.R.div_(N).float()
        self.R = None
        Rd_out = self.Rd.div_(N).float()
        self.Rd = None
        Ad_out = self.Ad.div_(N).float()
        self.Ad = None
        gbar_out = self.gsum.div_(N).float()
        self.gsum = None
        n_out = self.n.cpu()
        self.n = None
        return {"Hall": hall_out, "R": R_out, "Rd": Rd_out, "Ad": Ad_out, "gbar": gbar_out,
                "n": n_out, "ntok": self.N, "experts": self.ids}

    def load_state(self, state: dict, *, hall_state: dict | None = None) -> None:
        """Restore exact FP64 accumulators saved from earlier passes of a looped layer before feeding new calls."""
        if self.N != 0 or self.Wsum is not None:
            raise RuntimeError("ExpertTap.load_state must be called on a fresh tap before feeding calls")
        if state.get("format") != ETAP_ACCUM_FORMAT:
            raise ValueError(f"ExpertTap.load_state: unexpected format {state.get('format')!r}")
        if list(state.get("experts", ())) != self.ids:
            raise ValueError("ExpertTap.load_state: expert ids mismatch")
        D, I = int(self.R.shape[-1]), int(self.Rd.shape[-1])
        if int(state["D"]) != D or int(state["I"]) != I:
            raise ValueError(f"ExpertTap.load_state: dims ({state['D']}, {state['I']}) != ({D}, {I})")
        packed = bool(state.get("packed_triu", False))
        self.R.copy_(unpack_sym_f64(state["R"], D, device=self.dev) if packed else state["R"].to(self.dev, torch.float64))
        self.Rd.copy_(unpack_sym_f64(state["Rd"], I, device=self.dev) if packed else state["Rd"].to(self.dev, torch.float64))
        self.Ad.copy_(unpack_sym_f64(state["Ad"], I, device=self.dev) if packed else state["Ad"].to(self.dev, torch.float64))
        self.gsum.copy_(state["gsum"].to(self.dev, torch.float64))
        self.n.copy_(state["n"].to(self.dev, torch.long))
        self.N = int(state["N"])
        self.Wsum = None if state.get("Wsum") is None else float(state["Wsum"])
        if self.Hall is not None:
            hsrc = hall_state if hall_state is not None else state
            if hsrc.get("Hall") is None:
                raise ValueError("ExpertTap.load_state: missing Hall accumulator")
            if int(hsrc["D"]) != D or int(hsrc["N"]) != self.N:
                raise ValueError("ExpertTap.load_state: Hall dims or token count mismatch")
            h_packed = bool(hsrc.get("packed_triu", packed))
            self.Hall.copy_(
                unpack_sym_f64(hsrc["Hall"], D, device=self.dev) if h_packed else hsrc["Hall"].to(self.dev, torch.float64)
            )

    def save_state(self, *, packed_triu: bool = True, include_hall: bool = True, meta: dict | None = None) -> dict:
        """Snapshot exact FP64 accumulators to CPU (upper-triangle packed by default for 2x smaller storage)."""
        out = {
            "format": ETAP_ACCUM_FORMAT,
            "experts": list(self.ids),
            "D": int(self.R.shape[-1]),
            "I": int(self.Rd.shape[-1]),
            "packed_triu": bool(packed_triu),
            "Hall": (
                (pack_sym_f64(self.Hall.cpu()) if packed_triu else self.Hall.cpu().clone())
                if (include_hall and self.Hall is not None)
                else None
            ),
            "R": pack_sym_f64(self.R.cpu()) if packed_triu else self.R.cpu().clone(),
            "Rd": pack_sym_f64(self.Rd.cpu()) if packed_triu else self.Rd.cpu().clone(),
            "Ad": pack_sym_f64(self.Ad.cpu()) if packed_triu else self.Ad.cpu().clone(),
            "gsum": self.gsum.cpu().clone(),
            "n": self.n.cpu().clone(),
            "N": int(self.N),
            "Wsum": self.Wsum,
        }
        if meta:
            out.update(meta)
        return out

    def save_hall_state(self, *, packed_triu: bool = True, meta: dict | None = None) -> dict:
        """Snapshot only the layer-shared FP64 ``Hall`` accumulator to CPU."""
        if self.Hall is None:
            raise RuntimeError("ExpertTap.save_hall_state: Hall is not tracked on this tap")
        out = {
            "format": ETAP_ACCUM_FORMAT,
            "D": int(self.Hall.shape[-1]),
            "packed_triu": bool(packed_triu),
            "Hall": pack_sym_f64(self.Hall.cpu()) if packed_triu else self.Hall.cpu().clone(),
            "N": int(self.N),
            "Wsum": self.Wsum,
        }
        if meta:
            out.update(meta)
        return out


ETAP_ACCUM_FORMAT = "fitq-etap-accum/1"


def pack_sym_f64(m: torch.Tensor) -> torch.Tensor:
    """Pack symmetric ``[..., n, n]`` FP64 tensor(s) into upper-triangle ``[..., n*(n+1)//2]`` FP64."""
    n = int(m.shape[-1])
    if m.dim() < 2 or int(m.shape[-2]) != n:
        raise ValueError(f"pack_sym_f64: expected [..., n, n], got {tuple(m.shape)}")
    r, c = torch.triu_indices(n, n, device=m.device)
    return m[..., r, c].to(dtype=torch.float64).contiguous()


def unpack_sym_f64(triu: torch.Tensor, n: int, device=None) -> torch.Tensor:
    """Unpack upper-triangle ``[..., n*(n+1)//2]`` FP64 into symmetric ``[..., n, n]`` FP64 on ``device``."""
    n = int(n)
    expected = n * (n + 1) // 2
    if triu.dim() < 1 or int(triu.shape[-1]) != expected:
        raise ValueError(f"unpack_sym_f64: expected trailing dim {expected} for n={n}, got {tuple(triu.shape)}")
    dst_dev = torch.device(device) if device is not None else triu.device
    src = triu.to(device=dst_dev, dtype=torch.float64)
    out = torch.empty((*src.shape[:-1], n, n), dtype=torch.float64, device=dst_dev)
    r, c = torch.triu_indices(n, n, device=dst_dev)
    out[..., r, c] = src
    out[..., c, r] = src
    return out


def accumulate_loop_etap(
    ex,
    rec_calls,
    etap_dir: Path,
    tap_plans: list[tuple[int, list[int], list[str]]],
    *,
    device,
    sig: str,
    prev_apps: list[int],
    app_idx: int,
    packed_triu: bool = True,
) -> int:
    """Run ``ExpertTap`` online over one looped pass's calls and atomically accumulate FP64 stats per tap chunk.

    Crash-resume idempotent: if ``hall.pt`` or ``t{c0:04d}.pt`` already records ``prev_apps + [app_idx]`` with
    matching ``sig`` and ``experts``, that chunk is skipped; any other state raises ``RuntimeError``.
    Returns total bytes stored across ``etap_dir``.
    """
    from fitq.convert.runtime.atomic import atomic_torch_save
    from fitq.convert.runtime.streamio import calls_on

    etap_dir = Path(etap_dir)
    etap_dir.mkdir(parents=True, exist_ok=True)
    want_apps = list(prev_apps) + [int(app_idx)]
    hall_p = etap_dir / "hall.pt"
    hall_done = False
    prev_hall = None
    if hall_p.is_file():
        h_obj = torch.load(hall_p, weights_only=False)
        if h_obj.get("format") != ETAP_ACCUM_FORMAT or h_obj.get("sig") != sig:
            raise RuntimeError(f"{hall_p}: incompatible loop ExpertTap accumulator (sig/format mismatch)")
        if h_obj.get("apps") == want_apps:
            hall_done = True
        elif h_obj.get("apps") == list(prev_apps):
            prev_hall = h_obj
        else:
            raise RuntimeError(f"{hall_p}: expected apps {prev_apps} or {want_apps}, got {h_obj.get('apps')}")
    elif prev_apps:
        raise RuntimeError(f"{hall_p}: missing prior loop ExpertTap Hall accumulator for apps {prev_apps}")

    route_cache: dict = {}
    dummy_hall = torch.empty(0, device=device)
    for c0, es_tap, _keys in tap_plans:
        tp = etap_dir / f"t{c0:04d}.pt"
        prev_chunk = None
        if tp.is_file():
            c_obj = torch.load(tp, weights_only=False)
            if (
                c_obj.get("format") != ETAP_ACCUM_FORMAT
                or c_obj.get("sig") != sig
                or list(c_obj.get("experts", ())) != list(es_tap)
            ):
                raise RuntimeError(f"{tp}: incompatible loop ExpertTap chunk (sig/format/experts mismatch)")
            if c_obj.get("apps") == want_apps:
                continue
            if c_obj.get("apps") != list(prev_apps):
                raise RuntimeError(f"{tp}: expected apps {prev_apps} or {want_apps}, got {c_obj.get('apps')}")
            prev_chunk = c_obj
        elif prev_apps:
            raise RuntimeError(f"{tp}: missing prior loop ExpertTap chunk for apps {prev_apps}")

        need_hall = not hall_done
        tap = ExpertTap(
            ex,
            es_tap,
            cached_hall=(None if need_hall else dummy_hall),
            device=device,
            route_cache=route_cache,
        )
        if prev_chunk is not None:
            tap.load_state(prev_chunk, hall_state=(prev_hall if need_hall else None))
        for ci, (x, idx, w, *pw) in enumerate(calls_on(rec_calls, device)):
            tap.feed(x, idx.long(), w, pw[0] if pw else None, call_idx=ci)
        meta = {"sig": sig, "apps": want_apps}
        # Save hall.pt before t{c0}.pt so a crash between the two still replays only this chunk without duplicating Hall.
        if need_hall:
            atomic_torch_save(tap.save_hall_state(packed_triu=packed_triu, meta=meta), hall_p)
            hall_done = True
        atomic_torch_save(tap.save_state(packed_triu=packed_triu, include_hall=False, meta=meta), tp)
        del tap, prev_chunk
    route_cache.clear()
    return sum(p.stat().st_size for p in etap_dir.glob("*.pt"))


def load_loop_etap_chunk(
    etap_dir: Path,
    c0: int,
    es_tap: list[int],
    *,
    need_hall: bool,
    sig: str | None = None,
    expect_apps: list[int] | None = None,
) -> tuple[dict, dict | None]:
    """Load and validate one tap chunk's accumulated FP64 state (and optional ``hall.pt``) from ``etap_dir``."""
    etap_dir = Path(etap_dir)
    tp = etap_dir / f"t{c0:04d}.pt"
    if not tp.is_file():
        raise FileNotFoundError(f"{tp}: missing accumulated loop ExpertTap chunk")
    chunk_st = torch.load(tp, weights_only=False)
    if chunk_st.get("format") != ETAP_ACCUM_FORMAT:
        raise RuntimeError(f"{tp}: unexpected ExpertTap accumulator format {chunk_st.get('format')!r}")
    if sig is not None and chunk_st.get("sig") != sig:
        raise RuntimeError(f"{tp}: loop ExpertTap signature mismatch")
    if expect_apps is not None and chunk_st.get("apps") != list(expect_apps):
        raise RuntimeError(f"{tp}: loop ExpertTap apps {chunk_st.get('apps')} != expected {list(expect_apps)}")
    if list(chunk_st.get("experts", ())) != list(es_tap):
        raise RuntimeError(f"{tp}: loop ExpertTap experts mismatch")
    hall_st = None
    if need_hall:
        hp = etap_dir / "hall.pt"
        if not hp.is_file():
            raise FileNotFoundError(f"{hp}: missing accumulated loop ExpertTap Hall")
        hall_st = torch.load(hp, weights_only=False)
        if hall_st.get("format") != ETAP_ACCUM_FORMAT:
            raise RuntimeError(f"{hp}: unexpected ExpertTap Hall format {hall_st.get('format')!r}")
        if sig is not None and hall_st.get("sig") != sig:
            raise RuntimeError(f"{hp}: loop ExpertTap Hall signature mismatch")
        if expect_apps is not None and hall_st.get("apps") != list(expect_apps):
            raise RuntimeError(f"{hp}: loop ExpertTap Hall apps {hall_st.get('apps')} != expected {list(expect_apps)}")
    return chunk_st, hall_st


def shrink_alpha(n: torch.Tensor, N: int) -> torch.Tensor:
    """alpha = n / (n + N) (fp32; 0 at n = 0, 1/2 at n = N)."""
    n = torch.as_tensor(n).double()
    return (n / (n + N).clamp_min(1)).float()


EXPERT_STATS = ("blend", "routed", "all")


def expert_hessians(eres: dict, pos: list[int], down: bool, eps: float, N: int, device, mode: str = "blend"):
    """(quantisation H_e, routed metric R_e) for the experts at positions `pos` of the tap result, [C, n, n] fp32:
    blend (default): H_e = alpha R_e / gbar_e + (1 - alpha + eps) A, alpha = n_e / (n_e + N) (coverage blend;
    A = Hall, for down Ad_e: every token of the layer through expert e); routed (--expert-stats routed): alpha = 1,
    H_e = R_e / gbar_e + eps A (the expert's routed tokens; eps A keeps an expert without tokens rounded on A); all
    (EXL3's way): alpha = 0, H_e = (1 + eps) A."""
    if mode not in EXPERT_STATS:
        raise ValueError(f"expert statistics {mode!r}: one of {EXPERT_STATS}")
    R = (eres["Rd"] if down else eres["R"])[pos].to(device)
    A = eres["Ad"][pos].to(device) if down else eres["Hall"].to(device).expand(len(pos), -1, -1)
    gbar = eres["gbar"][pos].to(device).view(-1, 1, 1)
    Rg = R / gbar.clamp_min(1e-30)
    Rg.masked_fill_(~(gbar > 0), 0.0)   # = torch.where(gbar > 0, R / gbar, 0) (also for NaN gbar), no extra temporaries
    if mode == "blend":
        alpha = shrink_alpha(eres["n"][pos], N).to(device).view(-1, 1, 1)
    else:
        alpha = torch.full((len(pos), 1, 1), 1.0 if mode == "routed" else 0.0, device=device)
    # in place, same roundings as alpha * Rg + (1 - alpha + eps) * A: Rg is not read after this and the second term is
    # formed one expert at a time, so no [C, n, n] temporary sits next to Rg, R and A (A may be a view of Hall: read only)
    beta = 1 - alpha + eps
    Rg.mul_(alpha)
    for j in range(Rg.shape[0]):
        Rg[j].add_(A[j] * beta[j])
    return Rg, R


def cover_summary(n_base: torch.Tensor, n: torch.Tensor, N: int, ntok_base: int, ntok: int) -> dict:
    return {"N": int(N), "experts": int(n.numel()), "below_before": int((n_base < N).sum()),
            "below_after": int((n < N).sum()), "zero_after": int((n == 0).sum()), "min_n": int(n.min()),
            "tokens_base": int(ntok_base), "tokens_topup": int(ntok - ntok_base)}


def format_coverage_warning(cs: dict, layer_label: str) -> str | None:
    """Return an explicit warning when experts remain below the token floor after coverage scanning (D2)."""
    below = int(cs.get("below_after", 0))
    if below <= 0:
        return None
    total = int(cs.get("experts", 0))
    floor = int(cs.get("N", 0))
    min_n = int(cs.get("min_n", 0))
    zero = int(cs.get("zero_after", 0))
    return (
        f"WARNING: layer {layer_label}: {below} of {total} experts saw < {floor} tokens "
        f"(min={min_n}, zero={zero}); shrinkage fallback applied"
    )
