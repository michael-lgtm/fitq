# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Rounding of one decoder layer: every packed / plain linear and every routed expert through the one rounding module
(fitq.convert.twosided.round_items), returning the stored records (fitq.format.records) and per-tensor statistics.

Missing output statistics, uncalibrated linears, and unknown linears are all hard errors (no silent fallbacks).
"""
from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass, field

import torch
from fitq.convert.runtime.compat import mem_get_info as _cap_mem_get_info   # honours a memory-fraction cap

from fitq.convert.runtime import prof
from fitq.convert.expert_upload import expert_to_device
from fitq.convert.capture import ExpertTap, cover_summary, expert_hessians, load_loop_etap_chunk, shrink_alpha
from fitq.format.hadamard import Rotations, hadamard_matrix, rotate_hessian, rotate_weight, unrotate_weight
from fitq.convert.quantizers import Plain6Quantizer, Plain8Quantizer
from fitq.format.records import PackedTensor, Plain6Tensor, Plain8Tensor, SignVector
from fitq.convert.roles import OPTIONAL_ROLES, PACKED_ROLES, UnknownRole
from fitq.convert.rounding import HessianError, is_oom_error, proxy_error, proxy_errors
from fitq.convert.runner import wide_fp64_to_host
from fitq.convert.runtime.streamio import calls_on
from fitq.convert.twosided import Item, blockdiag, prepare_hout, prepare_hout_blocks, proxy2, proxy2_blocks, round_items

BLK = 128   # expert output-statistic block = output rotation block
# a chunk's gate_up and down experts in one round_items call: independent matrices, so identical results;
# the two kinds' wavefronts share the encoder calls and the concurrent lockstep groups (twosided.PIPE_GROUPS),
# keeping the GPU busy through each kind's short first and last wavefronts. False: one call per kind.
ROUND_KINDS_TOGETHER = True
_GC_EACH_TAP = os.environ.get("FITQ_GC_EACH_TAP", "") not in ("", "0")
_MEM_LOG = os.environ.get("FITQ_MEM_LOG", "") not in ("", "0")


class StatsError(RuntimeError):
    pass


@dataclass
class LayerCtx:
    """Everything that decides how a layer is rounded (all of it in the file signature)."""
    choice: object                  # fitq.format.codes.CodeChoice
    rots: Rotations
    device: str
    damp: float = 0.01
    damp_out: float = 1.0
    lazy: int = 128
    onesided: tuple | None = None   # linears rounded one-sided; None: the settings' rounding.onesided (no settings: none)
    twosided: bool = True           # --rounding: False = REFERENCE basic recipe (every linear and expert one-sided)
    dense_twosided: bool = True     # dense linears two-sided (dense models: recipe dr_t); MoE models: one-sided as
                                    # recipe c ran (policy, CB-Q16); routed experts two-sided unless --rounding
                                    # onesided
    experts_twosided: bool = True   # --moe-experts onesided: False = routed experts one-sided (needs no expert output
                                    # statistics; dense linears follow --moe-dense; the MTP block keeps True)
    attn_plain8: bool = False       # REFERENCE (D1 reproduction): attention / DeltaNet / shared expert plain 8-bit, one-sided
    sign_groups: str = "pinned"     # 'pinned' (shared expert gate/up share the routed experts' input signs) | 'legacy'
    moe_eps: float = 0.01
    cover_N: int | None = None      # coverage minimum N (--moe-cover-n; default 2 x d_in(gate/up))
    expert_chunk: int = 16          # experts per lockstep rounding call (memory; does not change the result)
    keep_orig: bool = False         # also return the original-basis fp32 weights (regression fingerprints)
    signs_done: set = field(default_factory=set)
    role_choice: dict = field(default_factory=dict)   # --role-code: trunk role -> CodeChoice, "plain8" / "plain6"
    width_choice: dict = field(default_factory=dict)  # --width-map: unit (fitq.convert.widthmap) -> CodeChoice / "plain8|6" / "exact"
    protect: object = None          # fitq.convert.protect.Protect (--protect; off: decisions only logged); MTP: None
    expert_stats: str = "blend"     # --expert-stats: routed experts' input statistics (capture.expert_hessians)
    up_lambda: float = 0.0          # --upstream-lambda / --upstream-rho: earlier layers' error (study option; both 0 = off,
    up_rho: float = 0.0             # the decided recipe bit for bit): see upstream_metric
    up_ridge: float | None = None   # --upstream-ridge: relative ridge of the correction (None: damp)
    moe_keep: int = 0               # --moe-keep: routed-expert t3p5/t4/t5/t6 keep cap for unmapped experts (0 = off)

    @property
    def up_on(self) -> bool:
        return self.up_lambda > 0 or self.up_rho > 0
    settings: object = None         # fitq.convert.settings.ModelSettings of the model (linear roles, shared-expert inputs)

    def __post_init__(self):
        if self.onesided is None:
            self.onesided = tuple(self.settings.onesided) if self.settings is not None else ()

    def choice_of(self, role: str, unit: str | None = None):
        """the CodeChoice of a tensor (unit: its fitq.convert.widthmap name; --width-map, else --role-code, else the file's
        code); "plain8" / "plain6" / "exact" for those tensors. An OPTIONAL role (fitq.convert.roles.OPTIONAL_ROLES: DeltaNet
        in_proj_a / b) is exact unless the width map names its unit (never the file's code)"""
        if unit is not None and unit in self.width_choice:
            return self.width_choice[unit]
        if role in OPTIONAL_ROLES:
            return "exact"
        c = self.role_choice.get(role, self.choice)
        if role == "experts" and self.moe_keep:
            from fitq.convert.widthmap import apply_moe_keep
            return apply_moe_keep(c, self.moe_keep)
        return c


def _neg(r) -> torch.Tensor:
    return (r.signs < 0).cpu()


def _sign_record(ctx: LayerCtx, key: str, U, out: list):
    if U.b <= 1:
        return
    if key not in ctx.signs_done:
        ctx.signs_done.add(key)
        out.append(SignVector(key=key, neg=_neg(U), block=U.b))


def local_name(name: str) -> str:
    """Module name relative to its decoder layer (the MTP block names its layer 'layers.0.')."""
    return name[len("layers.0."):] if name.startswith("layers.0.") else name


def role_of(name: str, st, layer: int | None = None) -> str:
    """role of a linear of a decoder layer / the MTP block by its module name (the model settings' linear_roles; layer:
    the decoder layer's index, -1 = the drafting block, needed where the role depends on the layer type)"""
    return st.linear_role(local_name(name), layer)


def in_key(ctx: LayerCtx, rk: str, name: str, leader: str) -> str:
    if ctx.sign_groups == "pinned" and local_name(name) in ctx.settings.shared_expert_inputs:
        return f"{rk}.in.{name[:len(name) - len(local_name(name))]}{ctx.settings.experts_module}.gate_up"
    return f"{rk}.in.{leader}"


def upstream_metric(H: torch.Tensor, up: dict, lam: float, rho: float, damp: float, ridge: float | None = None):
    """Rounding metric and target transform for the earlier layers' error eta = x~ - x at a linear's input (Activation
    Denoising, arXiv 2610.07522, Thm 1, with eta the measured error of the compressed stream instead of injected
    noise): min_Q E||Q (x + lam eta) - W (x + rho eta)||^2 + a ||Q - W||^2 has the minimiser W F with
        G0 = H + lam^2 N + lam (C + C^T),  G = G0 + a I,  F = (H + a I + lam C + rho C^T + rho lam N) G^-1,
    H = E[x x^T], C = E[x eta^T], N = E[eta eta^T]; a = ridge * mean diag G0 (ridge None: damp, the rounding's own
    relative damping of the metric; QEP's code: 1.0, the proximity to W that damps the correction). lam = 1, rho = 1 -
    beta: GPTAQ / QEP with strength beta (GPTAQ's code 0.25, QEP's default 0.5);
    lam = rho = 0: F = I, G0 = H (today). The objective E||W x - Q x~||^2 in a Kronecker H_out metric has the same
    minimiser, so two-sided rounding takes W F and G0 unchanged. Returns (G0 fp32, F fp64, record) on H's device."""
    G0 = H.double()
    C = up["C"].to(G0.device, dtype=torch.float64)
    N = up["N"].to(G0.device, dtype=torch.float64)
    if not (bool(torch.isfinite(G0).all()) and bool(torch.isfinite(C).all()) and bool(torch.isfinite(N).all())):
        raise HessianError("upstream_metric: H, C, or N contains NaN or Inf")
    trH = float(torch.diagonal(G0).sum())
    trN = float(torch.diagonal(N).sum())
    M = G0.clone()
    if lam != 0.0:
        M.add_(C, alpha=lam)
    if rho != 0.0:
        M.add_(C.T, alpha=rho)
        if lam != 0.0:
            M.add_(N, alpha=rho * lam)
    if lam != 0.0:
        G0.add_(N, alpha=lam * lam)
        G0.add_(C, alpha=lam)
        G0.add_(C.T, alpha=lam)
    del C, N
    G0 = 0.5 * (G0 + G0.T)
    trG0 = float(torch.diagonal(G0).sum())
    a = (damp if ridge is None else ridge) * (trG0 / G0.shape[0])
    G0_f32 = G0.float()
    G0.diagonal().add_(a)
    M.diagonal().add_(a)
    try:
        L = torch.linalg.cholesky(G0)
        del G0
        MT = M.T.contiguous()
        del M
        F = torch.cholesky_solve(MT, L).T.contiguous()   # M G^-1 (G symmetric)
        del MT, L
    except BaseException as e:
        if is_oom_error(e):
            raise
        if isinstance(e, (torch.linalg.LinAlgError, RuntimeError)):
            raise HessianError(f"upstream_metric: Cholesky factorization failed (G not positive definite): {e}") from e
        raise
    if not (bool(torch.isfinite(G0_f32).all()) and bool(torch.isfinite(F).all())):
        raise HessianError("upstream_metric: resulting G0 or F contains NaN or Inf")
    rec = dict(lam=lam, rho=rho, ridge=damp if ridge is None else ridge,
               drift=trN / max(trH, 1e-30),
               metric=trG0 / max(trH, 1e-30))
    return G0_f32, F, rec


_LARGE_DENSE_DIM = 12288


def _dense_vram_budget_bytes(dev) -> int | None:
    """VRAM budget for batching independent dense linears in ``round_dense`` (None on non-CUDA)."""
    dev_obj = torch.device(dev)
    if dev_obj.type != "cuda":
        return None
    free_b, _ = _cap_mem_get_info(dev_obj)
    cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
    return int(0.40 * (int(free_b) + cached_free))


def _dense_unit_vram_bytes(entries: list[dict]) -> tuple[int, int]:
    """Return ``(steady_bytes, peak_extra_bytes)`` estimated GPU VRAM for one atomic dense rounding unit."""
    steady = 0
    peak_extra = 0
    for e in entries:
        m, n, two = e["m"], e["n"], e["two"]
        if two:
            steady += m * m * 8 + (m * m + n * n + 5 * m * n) * 4
            big = max(m, n)
            peak_extra = max(peak_extra, 4 * big * big * 8)
        else:
            steady += (n * n + 5 * m * n) * 4
            peak_extra = max(peak_extra, 4 * n * n * 8)
    return steady, peak_extra


def _pack_dense_batches(entries: list[dict], budget_bytes: int | None) -> list[list[dict]]:
    """Group dense entries into bit-exact atomic units, then pack units into VRAM-bounded batches.

    Two-sided and plain linears are each independent; one-sided row-separable linears sharing the same
    ``(in_key, code_batch_key)`` stay together in one unit so ``torch.cat`` stacking stays bit-identical.
    """
    if not entries:
        return []
    units: list[list[dict]] = []
    one_groups: dict = {}
    for e in entries:
        if e["two"]:
            units.append([e])
        else:
            c = e["c"]
            bk = e["plain"] if e["plain"] is not None else (
                c.batch_key() if hasattr(c, "batch_key") else (
                    c.describe().get("code"), c.describe().get("effort"), c.describe().get("end"), c.describe().get("kernel")
                )
            )
            gkey = (e["key"], bk)
            grp = one_groups.get(gkey)
            if grp is None:
                grp = [e]
                one_groups[gkey] = grp
                units.append(grp)
            else:
                grp.append(e)
    if budget_bytes is None:
        return [[e for u in units for e in u]]
    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_steady = 0
    cur_peak = 0
    for u in units:
        u_steady, u_peak = _dense_unit_vram_bytes(u)
        if cur_batch and (cur_steady + u_steady + max(cur_peak, u_peak) > budget_bytes):
            batches.append(cur_batch)
            cur_batch = list(u)
            cur_steady = u_steady
            cur_peak = u_peak
        else:
            cur_batch.extend(u)
            cur_steady += u_steady
            cur_peak = max(cur_peak, u_peak)
    if cur_batch:
        batches.append(cur_batch)
    return batches


def _validate_dense_linears(layer, pfx: str, hres: dict) -> list[str]:
    names = list(hres["leader"])
    lin_names = [n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
    never = [n for n in lin_names if n not in hres["leader"]]
    if never:
        raise StatsError(f"{pfx}: linear(s) {never} never ran during calibration (no input statistics)")
    return names


def _classify_dense_linear(
    layer,
    name: str,
    l: int,
    pfx: str,
    rk: str,
    hres: dict,
    hout: dict | None,
    ctx: LayerCtx,
    n_tok: int,
    ck,
    log,
    *,
    log_floored: bool = True,
) -> tuple[str | None, dict | None, dict | None]:
    """Classify one dense linear identically for ``round_dense`` and ``plan_dense_tasks``.

    Returns ``(unit, entry_or_None, pstat_or_None)``. ``entry`` is ``None`` when the linear is
    skipped (non-quantized role) or kept ``exact`` (explicit/protected/all-zero). ``pstat`` is
    populated for both protected-exact AND protected-floored linears so ``round_dense`` and
    ``plan_dense_tasks`` never diverge on protection metadata.
    """
    role = role_of(name, ctx.settings, l)
    if role not in PACKED_ROLES and role not in OPTIONAL_ROLES:
        return None, None, None
    unit = f"{pfx}{ck(name)}"   # the tensor's checkpoint name without '.weight' (records keep checkpoint names)
    cur = ("plain8" if ctx.attn_plain8 and role in ("attn", "linear_attn", "shared")
           else ctx.choice_of(role, unit))
    c = cur
    pstat: dict | None = None
    if ctx.protect is not None and cur != "exact" and role not in OPTIONAL_ROLES:   # an optional role: the plan wins
        w = layer.get_submodule(name).weight
        share = min(1.0, hres["n"][hres["leader"][name]] / n_tok) if n_tok else 0.0
        want, info = ctx.protect.decide(role, cur, share, w.numel() * w.element_size(), w.numel(),
                                        mapped=unit in ctx.width_choice)   # the map's width wins
        if info is not None:
            if ctx.protect.mode == "off":
                ctx.protect.would[unit] = dict(role=role, **info)
                log(f"  would protect {unit}: {info['protect_from']} -> {info['protected']} "
                    f"({info['protect_why']}, share {info['share']:.3f}, +{info['delta_bytes'] / 1e6:.2f} MB)")
            else:
                c = want
                if unit in ctx.width_choice and (c == "exact" or log_floored):
                    log(f"  protect overrides the width map: {unit} {info['protect_from']} -> "
                        f"{info['protected']} ({info['protect_why']})")
                pstat = dict(role=role, shape=list(w.shape), **info)
    if c == "exact":
        return unit, None, pstat
    w_param = layer.get_submodule(name).weight.data
    if float(w_param.abs().max()) == 0.0:
        from fitq.convert.protect import label as protect_label
        pstat = dict(
            role=role,
            shape=list(w_param.shape),
            protected="exact",
            protect_from=protect_label(c),
            protect_why="all_zero",
            delta_bytes=0,
        )
        log(f"  {unit}: all-zero weight matrix -> storing exact")
        return unit, None, pstat
    leader = hres["leader"][name]
    n_in = int(hres["H"][leader].shape[0])
    m_out = int(w_param.shape[0])
    key = in_key(ctx, rk, name, leader)
    plain = c if c in ("plain8", "plain6") else None
    two = not plain and ctx.twosided and ctx.dense_twosided and local_name(name) not in ctx.onesided
    if two and (hout is None or name not in hout):
        raise StatsError(f"{pfx}: no output statistics for {name} (two-sided rounding needs them; no "
                         f"one-sided fallback)")
    return unit, {
        "name": name,
        "role": role,
        "unit": unit,
        "leader": leader,
        "key": key,
        "plain": plain,
        "two": two,
        "c": c,
        "m": m_out,
        "n": n_in,
        "numel": int(w_param.numel()),
    }, pstat


@torch.no_grad()
def round_dense(layer, l: int, pfx: str, rk: str, hres: dict, hout: dict | None, ctx: LayerCtx, log,
                only: set | None = None):
    """Dense linears of one block: a decoder layer (pfx 'model.language_model.layers.<l>.', rotation keys 'L<l>') or
    the MTP block (pfx 'mtp.', keys 'MTP'). hres: HessianHooks.result(); hout: {linear name: H_out [out, out]}
    (needed for every two-sided linear); only: these linears only (--upstream-stages input: one input group per call),
    None = all. Returns (records, stats, orig)."""
    dev = ctx.device
    names = _validate_dense_linears(layer, pfx, hres)
    pstats = {}
    n_tok = int(hres.get("n_tok") or max(hres.get("n", {}).values(), default=0))   # actual layer token count
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    order_entries: list[dict] = []
    for name in names:
        if only is not None and name not in only:
            continue
        unit, entry, pstat = _classify_dense_linear(layer, name, l, pfx, rk, hres, hout, ctx, n_tok, ck, log)
        if unit is not None and pstat is not None:
            pstats[unit] = pstat
        if entry is not None:
            order_entries.append(entry)

    batches = _pack_dense_batches(order_entries, _dense_vram_budget_bytes(dev))
    built_by_name: dict[str, tuple[str, object, object]] = {}
    stats_by_name: dict[str, tuple[str, dict]] = {}
    orig: dict = {}
    n_rounded = 0
    n_twosided = 0
    t_round_tot = 0.0
    is_cuda = torch.device(dev).type == "cuda"

    for batch in batches:
        items: list[Item] = []
        meta_b: dict = {}
        hoq_b: dict = {}
        h_gpu: dict[str, torch.Tensor] = {}
        hq_cache, up_cache = {}, {}
        slim_vram = is_cuda and any(max(e["m"], e["n"]) >= _LARGE_DENSE_DIM for e in batch)

        _ps = prof.start("dense.prep")   # FITQ_CONV_PROF: Hessian rotation, correction metric, output statistics
        for e in batch:
            name = e["name"]
            role, unit, leader, key, plain, two, c = (
                e["role"], e["unit"], e["leader"], e["key"], e["plain"], e["two"], e["c"]
            )
            H_src = hres["H"][leader]
            n_in = int(H_src.shape[0])
            up = ctx.up_on and leader in hres.get("up", {})
            host_metric = up and is_cuda and wide_fp64_to_host(dev, n_in, fp64_matrices=4)
            if host_metric:
                H = H_src.cpu()
            else:
                if leader not in h_gpu:
                    h_gpu[leader] = H_src.to(dev)
                H = h_gpu[leader]
            U = ctx.rots.get(key, n_in)
            if up and leader not in up_cache:
                if host_metric:
                    log(f"  {unit}: solving the {n_in}-wide upstream correction in host RAM")
                up_cache[leader] = upstream_metric(H, hres["up"][leader], ctx.up_lambda, ctx.up_rho, ctx.damp,
                                                   ctx.up_ridge)
            if (leader, key) not in hq_cache:
                metric = up_cache[leader][0].to(dev) if up else H
                hq_cache[(leader, key)] = rotate_hessian(metric, U)
                del metric
            Hq = hq_cache[(leader, key)]
            W = layer.get_submodule(name).weight.data.to(dev, torch.float32)
            V = ctx.rots.get(f"{rk}.out.{name}", W.shape[0])
            if up:   # the rounding target W F (original basis), rounded in the metric G
                correction = up_cache[leader][1]
                Wt = (W.to(device=correction.device, dtype=torch.float64) @ correction).to(dev, torch.float32)
                del correction
                pstats.setdefault(unit, {})["upstream"] = dict(
                    up_cache[leader][2], corr=float((Wt - W).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)))
                Wq = rotate_weight(Wt, U, V)
                del Wt
            else:
                Wq = rotate_weight(W, U, V)
            Hop = None
            if two:
                Ho = hout[name].to(dev)
                Hoq = rotate_hessian(Ho, V)
                del Ho
                on_host = is_cuda and wide_fp64_to_host(dev, int(Hoq.shape[0]), fp64_matrices=3)
                if on_host:
                    log(f"  {unit}: preparing and factoring {Hoq.shape[0]} x {Hoq.shape[1]} output Hessian in host RAM")
                Hop = prepare_hout(Hoq.cpu() if on_host else Hoq, ctx.damp_out)
                if ctx.up_on and not slim_vram:
                    hoq_b[name] = Hoq
                else:
                    del Hoq
            full = f"{unit}.weight"
            q = (Plain8Quantizer(full) if plain == "plain8" else Plain6Quantizer(full) if plain else c.quantizer(full))
            items.append(Item(name=name, W=Wq, H=Hq, q=q, Hop=Hop, group=key if not two else None, consume_w=(Hop is None)))
            meta_b[name] = (role, leader, key, None if slim_vram else W, U, V, plain, c, tuple(W.shape))
            if slim_vram:
                del W
        up_cache.clear()
        hq_cache.clear()
        if slim_vram:
            h_gpu.clear()
            torch.cuda.empty_cache()
        prof.stop(_ps)

        t0 = time.time()
        _ps = prof.start("dense.round_items")
        res = round_items(items, damp=ctx.damp, lazy=ctx.lazy)
        prof.stop(_ps)
        t_round_tot += time.time() - t0
        n_rounded += len(items)
        n_twosided += sum(r.twosided for r in res.values())

        for it in items:
            it.Hop = None
            r = res[it.name]
            role, leader, key, W_saved, U, V, plain, c, w_shape = meta_b[it.name]
            W = layer.get_submodule(it.name).weight.data.to(dev, torch.float32) if W_saved is None else W_saved
            H = hres["H"][leader].to(dev) if leader not in h_gpu else h_gpu[leader]
            Q = unrotate_weight(r.Q, U, V)
            ho_orig_norm = None
            if r.twosided and not ctx.up_on:
                Ho_orig = hout[it.name].to(dev, torch.float32)
                ho_orig_norm = Ho_orig / torch.diagonal(Ho_orig).mean().clamp_min(1e-30)
                del Ho_orig
            p1, p2_orig = proxy_errors(W, Q, H, ho_orig_norm)
            del ho_orig_norm
            st = dict(role=role, shape=list(w_shape), proxy=p1,
                      wmse=float((W - Q).pow(2).sum() / W.pow(2).sum().clamp_min(1e-30)), sec=r.sec,
                      twosided=r.twosided, dead_in=int((torch.diagonal(H) <= 0).sum()))
            if slim_vram:
                del W, H
            if (not (math.isfinite(st["proxy"]) and math.isfinite(st["wmse"]))
                    or (st["wmse"] > 1.0 and st["proxy"] > 1.0)):
                raise ValueError(
                    f"{pfx}{ck(it.name)}: runaway quantization error "
                    f"(wmse={st['wmse']:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                )
            if r.twosided:
                if not ctx.up_on:
                    st["proxy2"] = p2_orig
                else:
                    if it.name in hoq_b:
                        Hoq = hoq_b.pop(it.name)
                    else:
                        Ho = hout[it.name].to(dev)
                        Hoq = rotate_hessian(Ho, V)
                        del Ho
                    st["proxy2"] = proxy2(it.W, r.Q, it.H, Hoq / torch.diagonal(Hoq).mean().clamp_min(1e-30))
                    del Hoq
            unit = f"{pfx}{ck(it.name)}"
            st.update(pstats.pop(unit, {}))   # a floored tensor: its protection record
            stats_by_name[it.name] = (unit, st)
            if ctx.keep_orig:
                orig[it.name] = Q.cpu()
            del Q
            full = f"{unit}.weight"
            s16 = r.s.to(torch.float16).cpu()
            si_key = key if U.b > 1 else None
            o_neg = _neg(V) if V.b > 1 else None
            if plain == "plain8":
                rec = Plain8Tensor(name=full, layer=l, shape=w_shape, u8=r.u8.cpu(), s_row=s16,
                                   sign_in=si_key, rot_in=U.b, out_neg=o_neg, rot_out=V.b, role=role, stats=st)
            elif plain:
                rec = Plain6Tensor(name=full, layer=l, shape=w_shape, u6=r.u8.cpu(), s_row=s16,
                                   sign_in=si_key, rot_in=U.b, out_neg=o_neg, rot_out=V.b, role=role, stats=st)
            else:
                st_dtype = torch.int64 if getattr(c.pm, "is_split", False) else torch.int32
                rec = PackedTensor(name=full, layer=l, shape=w_shape, code=c.describe(),
                                   states=r.states.to(st_dtype).cpu(), s_row=s16, sign_in=si_key, rot_in=U.b,
                                   out_neg=o_neg, rot_out=V.b, role=role, stats=st)
            built_by_name[it.name] = (key, U, rec)
            it.W = None
            it.H = None
        del items, res, meta_b, hoq_b, h_gpu
        if slim_vram:
            torch.cuda.empty_cache()

    log(f"  {pfx}: {n_rounded} linears rounded ({n_twosided} two-sided) {t_round_tot:.1f}s")
    records, stats = [], {}
    for e in order_entries:
        name = e["name"]
        key, U, rec = built_by_name[name]
        unit, st = stats_by_name[name]
        stats[unit] = st
        _sign_record(ctx, key, U, records)
        records.append(rec)
    stats.update(pstats)   # protected exact tensors: their decision (convert.py writes them exact)
    return records, stats, orig


def plan_dense_tasks(layer, l: int, pfx: str, rk: str, hres: dict, hout: dict | None, ctx: LayerCtx, log,
                     only: set | None = None, stage: int = 0) -> dict:
    """Partition the independent dense linears of one stage into LPT-ordered, 100% bit-exact tasks.

    Model-agnostic (zero model/projection/shape hardcoding):
      - Every two-sided linear (dense H_out [m, m]) is its own independent task.
      - One-sided linears follow the exact grouping rule of `twosided._round_storage_order`:
        row-separable tile codes sharing the same `(in_key, code_choice)` stay in one task so
        `torch.cat` stacking matches 1-GPU bit-for-bit; non-row-separable linears (`plain8`, `plain6`)
        are each their own task.
      - Tasks are ordered by descending total weight count (LPT) so workers claim the heaviest linears first.
    Returns `{"tasks": [...], "order": [...], "pstats_exact": {...}}`.
    """
    names = _validate_dense_linears(layer, pfx, hres)
    n_tok = int(hres.get("n_tok") or max(hres.get("n", {}).values(), default=0))
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    order: list[str] = []
    pstats_exact: dict = {}
    groups: list[dict] = []
    one_groups: dict = {}
    for name in names:
        if only is not None and name not in only:
            continue
        unit, entry, pstat = _classify_dense_linear(
            layer, name, l, pfx, rk, hres, hout, ctx, n_tok, ck, log, log_floored=False,
        )
        if entry is None:
            if unit is not None and pstat is not None:
                pstats_exact[unit] = pstat
            continue
        numel = int(entry["numel"])
        leader = entry["leader"]
        key = entry["key"]
        plain = entry["plain"]
        two = bool(entry["two"])
        c = entry["c"]
        idx = len(order)
        order.append(name)
        if two:
            groups.append({"names": [name], "leaders": [leader], "numel": numel, "first_idx": idx, "two": two})
        else:
            bk = plain if plain is not None else (
                c.batch_key() if hasattr(c, "batch_key") else (
                    c.describe().get("code"), c.describe().get("effort"), c.describe().get("end"), c.describe().get("kernel")
                )
            )
            gkey = (key, bk)
            grp = one_groups.get(gkey)
            if grp is None:
                grp = {"names": [name], "leaders": [leader], "numel": numel, "first_idx": idx, "two": False}
                one_groups[gkey] = grp
                groups.append(grp)
            else:
                grp["names"].append(name)
                if leader not in grp["leaders"]:
                    grp["leaders"].append(leader)
                grp["numel"] += numel
    groups.sort(key=lambda g: (-g["numel"], g["first_idx"]))
    tasks = []
    for ti, g in enumerate(groups):
        tasks.append({
            "tag": f"d{stage:02d}_{ti:04d}",
            "names": list(g["names"]),
            "leaders": list(g["leaders"]),
            "numel": int(g["numel"]),
            "two": bool(g["two"]),
        })
    return {"tasks": tasks, "order": order, "pstats_exact": pstats_exact}


def assemble_dense_tasks(order: list[str], parts: list[dict], pfx: str, ctx: LayerCtx,
                         pstats_exact: dict | None = None) -> tuple[list, dict, dict]:
    """Assemble completed dense shard parts back into `(records, stats, orig)` in exact `round_dense` order.

    Places every `SignVector` right before the first tensor record referencing it (deduplicated via `ctx.signs_done`)
    so the assembled records, stats, and orig match single-process `round_dense` bit-for-bit.
    """
    ck = ctx.settings.checkpoint_local if ctx.settings is not None else (lambda n: n)
    signs_by_key: dict[str, SignVector] = {}
    rec_by_unit: dict[str, object] = {}
    all_stats: dict = {}
    all_orig: dict = {}
    for part in parts:
        for r in part["records"]:
            if isinstance(r, SignVector):
                prev = signs_by_key.get(r.key)
                if prev is not None:
                    if prev.block != r.block or not torch.equal(prev.neg, r.neg):
                        raise ValueError(f"dense shard assembly: sign vector mismatch for {r.key}")
                else:
                    signs_by_key[r.key] = r
            else:
                nm = r.name[:-len(".weight")] if r.name.endswith(".weight") else r.name
                rec_by_unit[nm] = r
        all_stats.update(part["stats"])
        all_orig.update(part.get("orig") or {})
    records, stats, orig = [], {}, {}
    for name in order:
        unit = f"{pfx}{ck(name)}"
        rec = rec_by_unit.get(unit)
        if rec is None:
            st_u = all_stats.get(unit)
            if isinstance(st_u, dict) and st_u.get("protected") == "exact":
                stats[unit] = st_u
                continue
            raise KeyError(unit)
        skey = getattr(rec, "sign_in", None)
        if skey is not None and skey not in ctx.signs_done:
            ctx.signs_done.add(skey)
            records.append(signs_by_key[skey])
        records.append(rec)
        stats[unit] = all_stats[unit]
        if name in all_orig:
            orig[name] = all_orig[name]
    if pstats_exact:
        stats.update(pstats_exact)
    return records, stats, orig


# ----------------------------------------------------------------------------------------------------------------------
# routed experts
# ----------------------------------------------------------------------------------------------------------------------
FALLBACKS = ("layer", "diag")


def blend(R: torch.Tensor, gsum: torch.Tensor, n: torch.Tensor, N: float, kind: str,
          A: torch.Tensor | None = None, ntok: int = 0) -> torch.Tensor:
    """Coverage blend of block output statistics -> per-token statistic [E, nb, b, b] fp64 (MoE rounding ers.blend,
    unchanged): alpha * R / gsum + (1 - alpha) * F, alpha = n / (n + N); F = 'layer' (down: the layer-wide all-token
    statistic A / ntok) or 'diag' (gate / up: the diagonal of the expert's own R / gsum; their outputs are private)."""
    assert kind in FALLBACKS, kind
    R = R.double()
    g = gsum.double().view(-1, 1, 1, 1)
    Rn = torch.where(g > 0, R / g.clamp_min(1e-300), torch.zeros_like(R))
    if N <= 0:
        return Rn
    if kind == "layer":
        F = (A.double() / max(int(ntok), 1)).unsqueeze(0)
    else:
        F = torch.diag_embed(torch.diagonal(Rn, dim1=-2, dim2=-1))
    a = (n.double() / (n.double() + N)).view(-1, 1, 1, 1)
    return a * Rn + (1 - a) * F


def rotate_blocks(Hb: torch.Tensor, signs: torch.Tensor, v_block: int | None = None) -> torch.Tensor:
    """V H V^T for block-diagonal H [nb, b, b] and V = blockdiag(Had_{vb}) diag(signs) where vb divides b:
    per block blockdiag(Had_{vb}) diag(s_k) H_kk diag(s_k) blockdiag(Had_{vb}) (fp64; ers.rotate_blocks)."""
    nb, b = Hb.shape[-3], Hb.shape[-1]
    vb = b if v_block is None else int(v_block)
    if vb <= 0 or vb > b or b % vb != 0:
        raise ValueError(f"v_block {vb} must divide block size {b}")
    s = signs.double().view(nb, b).to(Hb.device)
    h = hadamard_matrix(vb, Hb.device, torch.float64)
    X = Hb.double() * s.unsqueeze(-1) * s.unsqueeze(-2)
    if vb == b:
        return h @ X @ h
    m = b // vb
    lead = X.shape[:-2]
    Y = (h @ X.reshape(*lead, m, vb, b)).reshape(*lead, b, b)
    return (Y.reshape(*lead, b, m, vb) @ h).reshape(*lead, b, b)


def expert_out_blocks(hx: dict, es: list[int], p: str, D: int, device=None) -> torch.Tensor:
    """Blended output statistics [E', nb, b, b] (original basis, fp64) of projection p for experts es (MoE rounding
    HoutSource.blocks: down blends toward the layer-wide statistic, gate / up toward their own diagonal)."""
    key = {"gate": "Rg", "up": "Ru", "down": "Rd"}[p]
    if key not in hx:
        raise StatsError(f"output statistics lack {key} (projection {p}): no identity fallback")
    kind = "layer" if p == "down" else "diag"
    R, gsum, n, Ad = hx[key][es], hx["gsum"][es], hx["n"][es], hx.get("Ad")
    if device is not None:
        R, gsum, n = R.to(device), gsum.to(device), n.to(device)
        if Ad is not None:
            Ad = Ad.to(device)
    return blend(R, gsum, n, 2 * D, kind, Ad, hx.get("ntok", 0))


def asis_record(ex, kind: str, e: int, name: str, l: int, n, orig, got):
    """the pass-through record (nvfp4 / mxfp8, SPEC §5.10 / §5.11) of expert e's `kind` (gate_up | down) for width
    'asis' (keep as released): the shipped bytes of the block-scaled source the arch attached to the experts module
    (ex.fitq_blocks = {kind: (fitq.format.blockfp.BlockSource, row order | None)}, Qwen35Arch.expert_blocks), rows in the
    record's order. Checked: the bytes decode to the layer's own weights (the official loader's numbers in the
    module's dtype), so a wrong row order or source is a hard error. Its stats go to got['stats'], its fp32 values
    to got['orig'] (keep_orig)."""
    blocks = getattr(ex, "fitq_blocks", None) or {}
    if kind not in blocks:
        raise ValueError(f"{name}: width 'asis' (keep as released) needs the experts shipped block-scaled (NVFP4 / "
                         f"MXFP8 listed in hf_quant_config.json, fused {kind} tensor); this source has none")
    src, rows = blocks[kind]
    st = dict(role="experts", expert=e, kind=kind, stored=src.kind, proxy=0.0, proxy2=None, err=0.0, n=int(n),
              alpha=None, sec=0.0)
    rec = src.record(name, l, "experts", e, rows, stats=st)
    W = torch.from_numpy(src.values(e, rows))
    p = (ex.gate_up_proj if kind == "gate_up" else ex.down_proj)[e]
    if tuple(p.shape) != tuple(W.shape) or not torch.equal(p.detach().cpu(), W.to(p.dtype)):
        raise ValueError(f"{name}: the shipped bytes do not decode to the layer's own weights (row order of the "
                         f"block-scaled source, settings architecture.experts.gate_up_rows?)")
    rec.stats["shape"] = list(rec.shape)
    got["stats"][name] = rec.stats
    if orig is not None:
        got["orig"][(kind, e)] = W
    return rec


def _cuda_avail_vram_bytes(dev_obj: torch.device) -> int:
    free_b = int(_cap_mem_get_info(dev_obj)[0])
    cached_free = max(0, int(torch.cuda.memory_reserved(dev_obj)) - int(torch.cuda.memory_allocated(dev_obj)))
    return free_b + cached_free


def _max_onesided_expert_batch(I: int, D: int, dev) -> int:
    """Compute the VRAM-safe maximum number of one-sided MoE experts to group into one round_items() call.
    Accounts for peak live per-expert fp32 tensors across prep_sub + ldlq_multi (Ws, Wr, W, Q, capture states, Hq,
    R, Hr, U): (14 * I * D + 4 * D * D + 4 * I * I) * 4 bytes. On CUDA uses 45% of available device memory; on
    non-CUDA uses 1.5 GiB. Clamped to [1, 256]."""
    true_per_exp_b = (14 * I * D + 4 * D * D + 4 * I * I) * 4
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = int(0.45 * _cuda_avail_vram_bytes(dev_obj))
    else:
        vram_budget = int(1.5 * (1 << 30))
    return max(1, min(256, vram_budget // max(1, true_per_exp_b)))


def _max_twosided_expert_batch(I: int, D: int, dev, min_chunk: int) -> int:
    """Compute the VRAM-safe maximum number of two-sided MoE experts to group into one round_items() call.
    Accounts for peak live per-expert fp32 tensors + block-diagonal output factors across PIPE_GROUPS=2 streams.
    Clamped to [min_chunk, 64]."""
    per_exp_b = (24 * I * D + 6 * D * D + 6 * I * I + (2 * I + D) * BLK * 4) * 4
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = int(0.35 * _cuda_avail_vram_bytes(dev_obj))
    else:
        vram_budget = int(1.0 * (1 << 30))
    return max(int(min_chunk), min(64, vram_budget // max(1, per_exp_b)))


def _max_shared_down_expert_batch(I: int, D: int, dev) -> int:
    """Compute the VRAM-safe maximum number of routed ``down_proj`` experts to round together when using a
    full ``[D, D]`` shared-expert ``H_out`` factor (FP64 ``Hop`` + FP32 ``UoA`` + Cholesky workspace; separated
    from one-sided ``gate_up`` and without per-expert ``ho_norm``). Uncapped up to ``128`` based on live VRAM."""
    per_exp_b = D * D * 12 + (12 * I * D + 4 * I * I) * 4
    peak_chol_b = 4 * D * D * 8
    dev_obj = torch.device(dev)
    if dev_obj.type == "cuda":
        vram_budget = max(0, int(0.45 * _cuda_avail_vram_bytes(dev_obj)) - peak_chol_b)
    else:
        vram_budget = max(0, int(1.0 * (1 << 30)) - peak_chol_b)
    return max(1, min(128, vram_budget // max(1, per_exp_b)))


def _choice_sort_key(c) -> tuple:
    if isinstance(c, str):
        return (0, c, 0, "", "")
    return (1, str(c.name), int(c.keep), str(getattr(c, "end", "")), str(getattr(c, "kernel", "")))


def _choice_cost_weight(c) -> int:
    if isinstance(c, str):
        return 1 if c == "asis" else 16
    mult = 2 if str(c.name) in ("t2", "t2p5") else 1
    return max(1, int(c.keep)) * mult


def plan_expert_tap_chunks(
    E: int,
    tap_chunk: int,
    expert_chunk: int,
    ctx: LayerCtx,
    pfx: str,
    xm: str,
) -> list[tuple[int, list[int], list[str]]]:
    """Partition routed experts into code-homogeneous, LPT cost-ordered tap chunks of size ``<= tap_chunk``.

    Returns ``[(c0_offset, es_tap, sub_keys), ...]`` where each chunk's claim tag is ``t{c0_offset:04d}`` and
    sub-chunk keys are ``e{c0_offset + s0:04d}``. When ``E <= tap_chunk`` or all experts share one code, keys
    match legacy ``0, tap_chunk, ...`` / ``e0000, e0008, ...`` identically.
    """
    if E <= 0:
        return []
    tap_c = max(1, int(tap_chunk))
    exp_c = max(1, int(expert_chunk))
    sigs: list[tuple] = []
    costs: list[int] = []
    for e in range(E):
        c_gu = ctx.choice_of("experts", f"{pfx}{xm}.{e}.gate_up")
        c_dn = ctx.choice_of("experts", f"{pfx}{xm}.{e}.down")
        sigs.append((_choice_sort_key(c_gu), _choice_sort_key(c_dn)))
        costs.append(_choice_cost_weight(c_gu) + _choice_cost_weight(c_dn))

    if E <= tap_c:
        order = sorted(range(E), key=lambda e: (sigs[e], e))
        keys = [f"e{s0:04d}" for s0 in range(0, E, exp_c)]
        return [(0, order, keys)]

    buckets: dict[tuple, list[int]] = {}
    for e in range(E):
        buckets.setdefault(sigs[e], []).append(e)

    # Single uniform code: preserve exact legacy fixed-stride chunks
    if len(buckets) == 1:
        out: list[tuple[int, list[int], list[str]]] = []
        for c0 in range(0, E, tap_c):
            es = list(range(c0, min(E, c0 + tap_c)))
            keys = [f"e{c0 + s0:04d}" for s0 in range(0, len(es), exp_c)]
            out.append((c0, es, keys))
        return out

    raw_chunks: list[tuple[int, int, list[int]]] = []
    for es in buckets.values():
        B = len(es)
        if B <= tap_c:
            tot_cost = sum(costs[e] for e in es)
            raw_chunks.append((tot_cost, es[0], es))
        else:
            n_parts = math.ceil(B / tap_c)
            base_sz, rem = divmod(B, n_parts)
            off = 0
            for pi in range(n_parts):
                sz = base_sz + (1 if pi < rem else 0)
                sub = es[off : off + sz]
                off += sz
                raw_chunks.append((sum(costs[e] for e in sub), sub[0], sub))

    # LPT order: heaviest cost chunks first so multi-GPU workers claim slow t2/t2p5 buckets first
    raw_chunks.sort(key=lambda item: (-item[0], item[1]))
    plans: list[tuple[int, list[int], list[str]]] = []
    c0 = 0
    for _cost, _first_e, es in raw_chunks:
        keys = [f"e{c0 + s0:04d}" for s0 in range(0, len(es), exp_c)]
        plans.append((c0, es, keys))
        c0 += len(es)
    return plans


_SHARED_INPUT_SUFFIXES = ("gate_proj", "up_proj", ".w1", ".w3", "shared_up_proj")
_SHARED_DOWN_SUFFIXES = ("down_proj", "shared_down_proj", ".w2")


def shared_down_hout_from_dense(
    hout_dense: dict | None,
    D: int,
    settings=None,
    layer: int | None = None,
    kp: str = "",
) -> torch.Tensor | None:
    """Extract the shared-expert output projection's full ``[D, D]`` ``H_out`` from a layer's dense ``H_out`` dict.

    Returns ``None`` cleanly when ``hout_dense`` is absent or the model/layer has no shared expert (e.g.
    models without a shared expert or when two-sided ``H_out`` is disabled). Zero extra capture pass.
    """
    if not hout_dense or D <= 0:
        return None
    shared_inputs = set(getattr(settings, "shared_expert_inputs", ()) or ())
    preferred: list[tuple[str, torch.Tensor]] = []
    fallback: list[tuple[str, torch.Tensor]] = []
    for k in sorted(hout_dense):
        if kp and not k.startswith(kp):
            continue
        t = hout_dense[k]
        if not isinstance(t, torch.Tensor) or t.dim() != 2 or tuple(t.shape) != (int(D), int(D)):
            continue
        loc = local_name(k)
        if loc in shared_inputs:
            continue
        if settings is not None:
            from fitq.convert.settings import SettingsError
            try:
                role = role_of(k, settings, layer)
            except (UnknownRole, SettingsError):
                lr_map = getattr(settings, "linear_roles", None)
                role = lr_map.get(loc) if isinstance(lr_map, dict) else None
                if role is None:
                    continue
            if role != "shared":
                continue
            if loc.endswith(_SHARED_DOWN_SUFFIXES):
                preferred.append((k, t))
            elif not loc.endswith(_SHARED_INPUT_SUFFIXES):
                fallback.append((k, t))
        else:
            if ("shared_expert" in loc or "shared_down" in loc) and loc.endswith(_SHARED_DOWN_SUFFIXES):
                preferred.append((k, t))
    if preferred:
        return preferred[0][1]
    if fallback:
        return fallback[0][1]
    return None


@torch.no_grad()
def round_experts(ex, l: int, pfx: str, rk: str, kp: str, rec_calls: list, hx: dict | None, ctx: LayerCtx, log,
                  tap_chunk: int = 64, chunks=None, shared_down_hout: torch.Tensor | None = None,
                  prior_etap=None, prior_etap_sig: str | None = None, prior_etap_apps: list[int] | None = None):
    """All routed experts of one block: Hessians from the recorded calls (chunks of experts), output statistics hx
    (hout 'experts' dict), every expert's stacked gate/up [2I, D] and down [D, I] through round_items. pfx = record
    prefix of the block ('model.language_model.layers.<l>.' / 'mtp.layers.0.'), rk = rotation key prefix ('L<l>' /
    'MTP'), kp = module prefix of the experts inside the block for the keys ('' / 'layers.0.').
    shared_down_hout: optional full [D, D] shared-expert down_proj H_out from hl['dense']; when two-sided mode is
    active (ctx.twosided) and per-expert block H_out is off, routed experts' packed down_proj weights are rounded
    two-sided with shared_down_hout rotated by each expert's own output signs at ctx.damp_out (zero extra capture,
    +0 B file size). Falls back cleanly to one-sided when absent.
    chunks: None, or a store with load(key) -> saved dict | None, before() (budget check; may stop the run, resumable)
    and save(key, dict): every chunk of ctx.expert_chunk experts is saved when done and taken from the store on a
    resumed run. The result is identical either way: a chunk depends only on its experts' Hessian taps, rotations
    (per key), statistics and a fresh quantiser per expert.
    Returns (records, stats, orig_experts or None)."""
    dev = ctx.device
    E, I2, D = ex.gate_up_proj.shape
    I = ex.down_proj.shape[2]
    gated = (I2 == 2 * I)
    xm = ctx.settings.experts_module if ctx.settings is not None else "mlp.experts"   # the record names' experts module
    # --moe-experts onesided: routed experts one-sided, the rest as given; plain 6 / 8-bit experts are one-sided (as
    # every plain matrix) and "asis" experts are not rounded (kept as released: nvfp4 / mxfp8 records of the shipped
    # bytes, fitq.format.blockfp), so a layer whose experts are all plain / asis needs no expert output statistics
    two = ctx.twosided and ctx.experts_twosided and any(
        ctx.choice_of("experts", f"{pfx}{xm}.{e}.{k}") not in ("plain8", "plain6", "asis")
        for e in range(E) for k in ("gate_up", "down"))
    if hx is None and two:
        raise StatsError(f"{pfx}: no expert output statistics (two-sided experts need them)")
    if shared_down_hout is not None and (shared_down_hout.dim() != 2 or tuple(shared_down_hout.shape) != (D, D)):
        raise ValueError(
            f"{pfx}: shared_down_hout shape {tuple(shared_down_hout.shape)} != expected {(D, D)}"
        )
    use_shared_down = bool(
        ctx.twosided
        and not two
        and shared_down_hout is not None
        and any(
            ctx.choice_of("experts", f"{pfx}{xm}.{e}.down") not in ("plain8", "plain6", "asis")
            for e in range(E)
        )
    )
    Ho_shared_dev = shared_down_hout.to(dev) if use_shared_down else None
    Ho_shared_norm = (
        Ho_shared_dev.float() / torch.diagonal(Ho_shared_dev.float()).mean().clamp_min(1e-30)
        if Ho_shared_dev is not None
        else None
    )
    covN = 2 * D if ctx.cover_N is None else ctx.cover_N
    records, stats = [], {}
    orig = {"gate_up_proj": torch.empty(E, I2, D), "down_proj": torch.empty(E, D, I)} if ctx.keep_orig else None
    k_gu = f"{rk}.in.{kp}{xm}.gate_up"
    U_gu = ctx.rots.get(k_gu, D)
    _sign_record(ctx, k_gu, U_gu, records)
    outs: dict = {}        # tap-chunk offset -> its sub-chunk results in order (assembled in canonical 0..E-1 order below)
    deferred: dict = {}    # tap chunks another process (a card worker) has claimed: their parts are awaited
    claim = getattr(chunks, "claim", None)

    tap_plans = plan_expert_tap_chunks(E, tap_chunk, ctx.expert_chunk, ctx, pfx, xm)
    tap_by_c0 = {c0: (es_tap, keys) for c0, es_tap, keys in tap_plans}
    flat_order = [e for _, es_tap, _ in tap_plans for e in es_tap]
    reordered = (flat_order != list(range(E))) or any(len(es) != tap_chunk for _, es, _ in tap_plans[:-1])
    queue, qi = [c0 for c0, _, _ in tap_plans], 0
    cached_hall = None
    route_cache: dict = {}
    while qi < len(queue) or deferred:
        if qi == len(queue):   # only chunks claimed by other processes are left: poll all deferred without HOL blocking
            poll_fn = getattr(chunks, "poll", None)
            if poll_fn is not None:
                progressed = False
                for c0, keys in list(deferred.items()):
                    status, got_all = poll_fn(f"t{c0:04d}", keys)
                    if status == "done":
                        del deferred[c0]
                        outs[c0] = got_all
                        progressed = True
                    elif status == "taken_over":
                        del deferred[c0]
                        queue.append(c0)
                        progressed = True
                        break   # immediately work the chunk we just claimed instead of blocking on another worker
                if progressed:
                    continue
                # None ready or stale yet: let store enforce defer/Pending, budget check, and poll sleep
                c0_first, keys_first = next(iter(deferred.items()))
                chunks.wait_tick(f"t{c0_first:04d}", keys_first)
                continue
            for c0, keys in list(deferred.items()):
                del deferred[c0]
                got_all = chunks.wait(f"t{c0:04d}", keys)
                if got_all is None:            # its claimer stopped: this process took the chunk over
                    queue.append(c0)
                    break
                outs[c0] = got_all
            continue
        c0 = queue[qi]
        qi += 1
        es_tap, keys = tap_by_c0[c0]
        starts = list(range(0, len(es_tap), ctx.expert_chunk))
        saved = {e0: (chunks.load(k) if chunks is not None else None) for e0, k in zip(starts, keys)}
        if claim is not None and any(v is None for v in saved.values()) and not claim(f"t{c0:04d}"):
            deferred[c0] = keys
            continue
        eres = None
        if any(v is None for v in saved.values()):
            _ps = prof.start("experts.tap")   # FITQ_CONV_PROF (off: None)
            tap = ExpertTap(ex, es_tap, cached_hall=cached_hall, device=dev, route_cache=route_cache)
            if prior_etap is not None:
                chunk_st, hall_st = load_loop_etap_chunk(
                    prior_etap,
                    c0,
                    es_tap,
                    need_hall=(cached_hall is None),
                    sig=prior_etap_sig,
                    expect_apps=prior_etap_apps,
                )
                tap.load_state(chunk_st, hall_state=hall_st)
                del chunk_st, hall_st
            # the calls loaded, pinned and copied to the card one call ahead (fitq.convert.runtime.streamio): the same tensors
            for ci, (x, idx, w, *pw) in enumerate(calls_on(rec_calls, dev)):   # pw: --position-weights (4-element calls)
                tap.feed(x, idx.long(), w, pw[0] if pw else None, call_idx=ci)
            eres = tap.result(consume=True)
            if _GC_EACH_TAP:
                # card tensors that are only reachable through reference cycles wait for the cyclic collector, which
                # runs rarely in a long layer: collect once per tap group (frees unreachable objects only)
                gc.collect()
            if _MEM_LOG and torch.cuda.is_available():
                log(f"  mem tap {c0:04d}: allocated {torch.cuda.memory_allocated(dev) / 2 ** 30:.2f} GiB")
            if cached_hall is None:
                cached_hall = eres["Hall"]
            del tap
            prof.stop(_ps)
        if two:
            max_batch_exps = _max_twosided_expert_batch(I, D, dev, ctx.expert_chunk)
            max_dn_batch = max_batch_exps
        elif use_shared_down:
            # Separate one-sided gate_up from two-sided down so gate_up batches 64-128+ experts without down's VRAM tax!
            max_batch_exps = _max_onesided_expert_batch(I, D, dev)
            max_dn_batch = _max_shared_down_expert_batch(I, D, dev)
        else:
            max_batch_exps = _max_onesided_expert_batch(I, D, dev)
            max_dn_batch = max_batch_exps
        if ex.gate_up_proj.device != torch.device(dev) or getattr(ex, "_offload_experts", False):
            off_c = getattr(ex, "_offload_expert_chunk", None)
            if off_c is not None and int(off_c) > 0:
                max_batch_exps = min(max_batch_exps, max(ctx.expert_chunk, int(off_c)))
                max_dn_batch = min(max_dn_batch, max(ctx.expert_chunk, int(off_c)))
        got_by_e0: dict[int, dict] = {e0: saved[e0] for e0 in starts if saved[e0] is not None}
        unsaved_e0 = [e0 for e0 in starts if saved[e0] is None]
        if unsaved_e0:
            total_unsaved = sum(min(len(es_tap), e0 + ctx.expert_chunk) - e0 for e0 in unsaved_e0)
            if total_unsaved > max_batch_exps and len(unsaved_e0) > 1:
                # Order unsaved sub-chunks by dominant (code, keep) signature when splitting into multiple
                # VRAM-bounded batches so minority-code experts group together rather than fragmenting.
                def _sub_code_sig(e0: int):
                    counts: dict[tuple, int] = {}
                    for pos in range(e0, min(len(es_tap), e0 + ctx.expert_chunk)):
                        e = es_tap[pos]
                        for kind in ("gate_up", "down"):
                            c = ctx.choice_of("experts", f"{pfx}{xm}.{e}.{kind}")
                            ck = (c, 0) if isinstance(c, str) else (c.name, int(c.keep))
                            counts[ck] = counts.get(ck, 0) + 1
                    dom = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else ("", 0)
                    return (dom, e0)

                unsaved_e0 = sorted(unsaved_e0, key=_sub_code_sig)
            run_batches: list[list[int]] = []
            cur_batch: list[int] = []
            cur_exps = 0
            for e0 in unsaved_e0:
                n_e = min(len(es_tap), e0 + ctx.expert_chunk) - e0
                if cur_batch and cur_exps + n_e > max_batch_exps:
                    run_batches.append(cur_batch)
                    cur_batch = [e0]
                    cur_exps = n_e
                else:
                    cur_batch.append(e0)
                    cur_exps += n_e
            if cur_batch:
                run_batches.append(cur_batch)
        else:
            run_batches = []
        for run_e0 in run_batches:
            if chunks is not None:
                chunks.before()
            _pc = prof.start("experts.chunk")

            def prep_sub(down, pos_sub, es_sub, got_sub, *, defer_shared_hop: bool = False):
                """one sub-chunk's items of one kind (gate_up or down) with what their records need"""
                projs = ("down",) if down else (("gate", "up") if gated else ("up",))
                _ps = prof.start("experts.hessians")
                Hq, R = expert_hessians(eres, pos_sub, down, ctx.moe_eps, covN, dev, mode=ctx.expert_stats)
                prof.stop(_ps)
                _ps = prof.start("experts.hout_blocks")
                hb = {p: expert_out_blocks(hx, es_sub, p, D, device=dev) for p in projs} if two else None
                prof.stop(_ps)
                _ps = prof.start("experts.prep")
                items, aux, srec = [], {}, []
                for i, e in enumerate(es_sub):
                    kind = "down" if down else "gate_up"
                    full = f"{pfx}{xm}.{e}.{kind}"
                    c = ctx.choice_of("experts", full)
                    if c == "asis":   # kept as released: the shipped bytes (rows in the record's order)
                        srec.append(asis_record(ex, kind, e, full, l, eres["n"][pos_sub[i]], orig, got_sub))
                        continue
                    k_dn = f"{rk}.in.{kp}{xm}.{e}.down"
                    U = ctx.rots.get(k_dn, I) if down else U_gu
                    if down:
                        _sign_record(ctx, k_dn, U, srec)
                    plain = c if c in ("plain8", "plain6") else None
                    two_e = two and not plain   # plain 6 / 8-bit experts: one-sided, as every plain matrix (their
                    #                             output statistic, when the layer has one, only scores them: proxy2)
                    shared_dn_e = down and use_shared_down and not plain
                    Ws, Vs, Hps = [], [], []
                    for p in projs:
                        Wp = expert_to_device((ex.down_proj[e] if down else
                              (ex.gate_up_proj[e] if not gated else
                               (ex.gate_up_proj[e, :I] if p == "gate" else ex.gate_up_proj[e, I:]))), dev, torch.float32)
                        Vp = ctx.rots.get(f"{rk}.out.{kp}{xm}.{e}.{p}", Wp.shape[0])
                        if two and (Vp.b <= 0 or Vp.b > BLK or BLK % Vp.b != 0):
                            raise ValueError(f"expert output rotation block {Vp.b} must divide {BLK} (the experts' output "
                                             f"statistics are {BLK}-blocks: --rot-out-max must be <= {BLK} with "
                                             f"two-sided experts)")
                        if two:
                            Hp = prepare_hout_blocks(hb[p][i], ctx.damp_out)
                            Hps.append(rotate_blocks(Hp, Vp.signs, v_block=Vp.b))
                        Ws.append(Wp)
                        Vs.append(Vp)
                    if len({v.b for v in Vs}) != 1:
                        raise ValueError(
                            f"{full}: fused expert halves disagree on rot_out block size "
                            f"({dict(zip(projs, (v.b for v in Vs)))}); FITQ 1.0 stores one rot_out per tensor"
                        )
                    Wr = torch.cat([rotate_weight(Wp, U, Vp) for Wp, Vp in zip(Ws, Vs)])
                    Hob = torch.cat(Hps) if two else None
                    if two_e:
                        hop_item = Hob
                    elif shared_dn_e and not defer_shared_hop:
                        Hoq = rotate_hessian(Ho_shared_dev, Vs[0])
                        hop_item = prepare_hout(Hoq, ctx.damp_out)
                        del Hoq
                    else:
                        hop_item = None
                    q = (Plain8Quantizer(full) if plain == "plain8" else Plain6Quantizer(full) if plain
                         else c.quantizer(full))
                    need_it_w = bool(hop_item is not None or Hob is not None or shared_dn_e)
                    items.append(
                        Item(name=full, W=Wr, H=rotate_hessian(Hq[i], U), q=q, Hop=hop_item, consume_w=(not need_it_w))
                    )
                    aux[full] = (i, e, kind, Ws, Vs, U, Hob, plain, c, shared_dn_e)
                prof.stop(_ps)
                return down, Hq, R, items, aux, srec

            def post_sub(down, Hq, R, items, aux, srec, res, pos_sub, got_sub):
                got_sub["records"].extend(srec)   # the down experts' sign vectors (and asis records) first, as before
                for it in items:
                    it.Hop = None
                    r = res[it.name]
                    i, e, kind, Ws, Vs, U, Hob, plain, c, shared_dn_e = aux[it.name]   # i: the expert's place in the chunk
                    W = torch.cat(Ws)
                    if len({v.b for v in Vs}) != 1:
                        raise ValueError(
                            f"{it.name}: fused expert halves disagree on rot_out block size "
                            f"({[v.b for v in Vs]}); FITQ 1.0 stores one rot_out per tensor"
                        )
                    out_neg = torch.cat([_neg(v) for v in Vs]) if Vs[0].b > 1 else None
                    Qparts, r0 = [], 0
                    for Wp, Vp in zip(Ws, Vs):
                        Qparts.append(unrotate_weight(r.Q[r0:r0 + Wp.shape[0]], U, Vp))
                        r0 += Wp.shape[0]
                    Q = torch.cat(Qparts)
                    if Hob is not None:
                        p1 = proxy_error(W, Q, Hq[i])
                        p2 = proxy2_blocks(it.W, r.Q, it.H, Hob)
                    elif down and use_shared_down and Ho_shared_norm is not None:
                        # Orthogonal invariance: reuse Ho_shared_norm + dW@H / W@H from proxy_error (0 extra Ho rotation!)
                        p1, p2 = proxy_errors(W, Q, Hq[i], Ho_shared_norm)
                    else:
                        p1 = proxy_error(W, Q, Hq[i])
                        p2 = None
                    st = dict(role="experts", shape=list(W.shape), expert=e, kind=kind,
                              proxy=p1,
                              proxy2=p2,
                              err=float((((W - Q) @ R[i]) * (W - Q)).sum()), n=int(eres["n"][pos_sub[i]]),
                              alpha=(float(shrink_alpha(eres["n"][pos_sub[i]], covN)) if ctx.expert_stats == "blend"
                                     else 1.0 if ctx.expert_stats == "routed" else 0.0), sec=r.sec)
                    w_norm2 = float(W.pow(2).sum())
                    if w_norm2 > 0.0:
                        wmse_e = float((W - Q).pow(2).sum()) / w_norm2
                        if (not (math.isfinite(st["proxy"]) and math.isfinite(wmse_e))
                                or (wmse_e > 1.0 and st["proxy"] > 1.0)):
                            raise ValueError(
                                f"{it.name}: runaway quantization error "
                                f"(wmse={wmse_e:.4g}, proxy={st['proxy']:.4g}); refusing to write damaged tensor"
                            )
                    got_sub["stats"][it.name] = st
                    if orig is not None:
                        got_sub["orig"][(kind, e)] = Q.cpu()
                    si_exp = (f"{rk}.in.{kp}{xm}.{e}.down" if down else k_gu) if U.b > 1 else None
                    common = dict(name=it.name, layer=l, shape=tuple(W.shape), s_row=r.s.to(torch.float16).cpu(),
                                  sign_in=si_exp,   # this expert's own (or None when rot_in == 1)
                                  rot_in=U.b, out_neg=out_neg, rot_out=Vs[0].b, role="experts", stats=st)
                    if plain == "plain8":
                        got_sub["records"].append(Plain8Tensor(u8=r.u8.cpu(), **common))
                    elif plain:
                        got_sub["records"].append(Plain6Tensor(u6=r.u8.cpu(), **common))
                    else:
                        st_dtype = torch.int64 if getattr(c.pm, "is_split", False) else torch.int32
                        got_sub["records"].append(PackedTensor(code=c.describe(),
                                                               states=r.states.to(st_dtype).cpu(), **common))

            def _round_chunked_shared_down(items_dn: list[Item], aux_dn: dict) -> dict:
                """Round shared-H_out down items in VRAM-safe slices when max_dn_batch < len(items_dn)."""
                res_dn = {}
                step = max(1, int(max_dn_batch))
                for s0 in range(0, len(items_dn), step):
                    sl = items_dn[s0:s0 + step]
                    for it in sl:
                        if aux_dn[it.name][9]:
                            Hoq = rotate_hessian(Ho_shared_dev, aux_dn[it.name][4][0])
                            it.Hop = prepare_hout(Hoq, ctx.damp_out)
                            del Hoq
                    sub_res = round_items(sl, damp=ctx.damp, lazy=ctx.lazy)
                    for it in sl:
                        it.Hop = None
                    res_dn.update(sub_res)
                return res_dn

            sub_entries = []
            for e0 in run_e0:
                pos_sub = list(range(e0, min(len(es_tap), e0 + ctx.expert_chunk)))
                es_sub = [es_tap[i] for i in pos_sub]
                got_sub = {"records": [], "stats": {}, "orig": {}}
                sub_entries.append((pos_sub, es_sub, got_sub))

            slim_shared_down = bool(
                use_shared_down
                and sum(len(pos_sub) for pos_sub, _, _ in sub_entries) > max_dn_batch
            )
            if ROUND_KINDS_TOGETHER and not use_shared_down:   # gate_up and down of same rounding mode in one call
                prepped = [
                    (pos_sub, es_sub, got_sub, [prep_sub(False, pos_sub, es_sub, got_sub), prep_sub(True, pos_sub, es_sub, got_sub)])
                    for pos_sub, es_sub, got_sub in sub_entries
                ]
                _ps = prof.start("experts.round_items")
                its = [it for _, _, _, kinds in prepped for k in kinds for it in k[3]]
                res = round_items(its, damp=ctx.damp, lazy=ctx.lazy) if its else {}   # {}: every expert asis
                for it in its:
                    it.Hop = None
                prof.stop(_ps)
                for pos_sub, _es_sub, got_sub, kinds in prepped:
                    for k in kinds:
                        post_sub(*k, res, pos_sub, got_sub)
                # the loop targets still reference the last sub-chunk's Hessians, items and weights: drop them so
                # they are not carried into the next tap group
                del prepped, res, its
                kinds = k = it = None
            else:
                for down in (False, True):
                    defer_hop = bool(down and slim_shared_down)
                    prepped = [
                        (pos_sub, got_sub, prep_sub(down, pos_sub, es_sub, got_sub, defer_shared_hop=defer_hop))
                        for pos_sub, es_sub, got_sub in sub_entries
                    ]
                    _ps = prof.start("experts.round_items")
                    its = [it for _, _, k in prepped for it in k[3]]
                    if not its:
                        res = {}
                    elif defer_hop:
                        merged_aux = {}
                        for _, _, k in prepped:
                            merged_aux.update(k[4])
                        res = _round_chunked_shared_down(its, merged_aux)
                    else:
                        res = round_items(its, damp=ctx.damp, lazy=ctx.lazy)
                        for it in its:
                            it.Hop = None
                    prof.stop(_ps)
                    for pos_sub, got_sub, k in prepped:
                        post_sub(*k, res, pos_sub, got_sub)
                    del prepped, res, its
                    k = it = merged_aux = None   # as above: nothing of this kind's batch outlives it
            prof.stop(_pc)
            if chunks is not None:
                batch_items = [(f"e{c0 + e0:04d}", got_sub) for e0, (_pos_sub, _es_sub, got_sub) in zip(run_e0, sub_entries)]
                if len(batch_items) > 1 and hasattr(chunks, "save_batch"):
                    chunks.save_batch(batch_items)
                else:
                    for key, got_sub in batch_items:
                        chunks.save(key, got_sub)
            for e0, (_pos_sub, _es_sub, got_sub) in zip(run_e0, sub_entries):
                got_by_e0[e0] = got_sub
        outs[c0] = [got_by_e0[e0] for e0 in starts]
        del eres
    route_cache.clear()
    del Ho_shared_dev, Ho_shared_norm
    if not reordered:
        for c0 in sorted(outs):
            for got in outs[c0]:
                records += got["records"]
                stats.update(got["stats"])
                if orig is not None:
                    for (kind, e), Q in got["orig"].items():
                        orig["down_proj" if kind == "down" else "gate_up_proj"][e] = Q
    else:
        gu_asis_by_e: dict[int, object] = {}
        gu_rec_by_e: dict[int, object] = {}
        dn_pre_by_e: dict[int, object] = {}
        dn_rec_by_e: dict[int, object] = {}
        stats_all: dict = {}
        rec_pfx = f"{pfx}{xm}."
        sign_pfx = f"{rk}.in.{kp}{xm}."
        for c0 in sorted(outs):
            for got in outs[c0]:
                stats_all.update(got["stats"])
                if orig is not None:
                    for (kind, e), Q in got["orig"].items():
                        orig["down_proj" if kind == "down" else "gate_up_proj"][e] = Q
                for rec in got["records"]:
                    is_sign = isinstance(rec, SignVector) or (
                        hasattr(rec, "entry") and isinstance(rec.entry, dict) and rec.entry.get("kind") == "signs"
                    )
                    if is_sign:
                        rkey = rec.key if isinstance(rec, SignVector) else rec.name
                        if rkey.startswith(sign_pfx) and rkey.endswith(".down"):
                            e_idx = int(rkey[len(sign_pfx):-len(".down")])
                            dn_pre_by_e[e_idx] = rec
                        else:
                            records.append(rec)
                        continue
                    rname = rec.name
                    is_asis = (
                        type(rec).__name__ in ("NVFP4Tensor", "MXFP8Tensor")
                        or (hasattr(rec, "entry") and isinstance(rec.entry, dict)
                            and rec.entry.get("kind") in ("nvfp4", "mxfp8"))
                    )
                    if rname.startswith(rec_pfx) and rname.endswith(".gate_up"):
                        e_idx = int(rname[len(rec_pfx):-len(".gate_up")])
                        (gu_asis_by_e if is_asis else gu_rec_by_e)[e_idx] = rec
                    elif rname.startswith(rec_pfx) and rname.endswith(".down"):
                        e_idx = int(rname[len(rec_pfx):-len(".down")])
                        (dn_pre_by_e if is_asis else dn_rec_by_e)[e_idx] = rec
                    else:
                        records.append(rec)
        for ec0 in range(0, E, ctx.expert_chunk):
            es_canon = range(ec0, min(E, ec0 + ctx.expert_chunk))
            for e_idx in es_canon:
                if e_idx in gu_asis_by_e:
                    records.append(gu_asis_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in gu_rec_by_e:
                    records.append(gu_rec_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in dn_pre_by_e:
                    records.append(dn_pre_by_e[e_idx])
            for e_idx in es_canon:
                if e_idx in dn_rec_by_e:
                    records.append(dn_rec_by_e[e_idx])
            for e_idx in es_canon:
                k_g = f"{rec_pfx}{e_idx}.gate_up"
                if k_g in stats_all:
                    stats[k_g] = stats_all.pop(k_g)
            for e_idx in es_canon:
                k_d = f"{rec_pfx}{e_idx}.down"
                if k_d in stats_all:
                    stats[k_d] = stats_all.pop(k_d)
        if stats_all:
            stats.update(stats_all)
    mode_lbl = "two-sided" if two else ("down-two-sided (shared H_out)" if use_shared_down else "one-sided")
    log(f"  {pfx}: {E} experts rounded ({mode_lbl})")
    return records, stats, orig


def coverage_record(n_base, n, N, ntok_base, ntok) -> dict:
    return cover_summary(n_base, n, N, ntok_base, ntok)
