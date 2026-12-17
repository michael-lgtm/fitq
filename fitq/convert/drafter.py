# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Drafter files: a speculative-decoding drafter stored as its own FITQ file, paired to one target (FORMAT.md §4.2.4).

    fitq drafter --model DRAFTER_DIR --target TARGET.fitq --out DRAFTER.fitq [--linear plain8|t4|t5|t6]
    fitq drafter --model MODEL_DIR --prefix PREFIX --target TARGET.fitq --out DRAFTER.fitq ...

Two sources, one file layout:
- a standalone drafter checkpoint (e.g. DFlash2): every tensor of the directory;
- a drafter built into a model's own checkpoint: ``--prefix`` selects its tensors.

Rounding (H = I, no input statistics):
- ``plain8`` (default): unrotated by default (``rot_in = 1``, ``rot_out = 1``, zero sign vectors;
  pass ``--rot-in-max`` to enable rotated basis W U^T with input sign key ``DRAFT.in.<module>``),
  rounded to nearest per row with ``Plain8Quantizer`` (fp16 row scale).
- ``t4`` / ``t5`` / ``t6`` (split-trellis V=4 packed codes): rotated basis W U^T
  (``rot_out = 1``, Hadamard block = largest power of two dividing K capped by ``--rot-in-max``),
  fp16 RMS row scale, tail-biting beam Viterbi with H = I (no tap capture needed, zero target KL impact).
- Optional ``--hot-vocab FILE.bin`` (``uint32[K]``, K > 0 and K % 128 == 0, unique token ids):
  embeds the hot vocabulary table as an exact U32 record ``hot_vocab`` (role ``drafter``) and
  records ``meta.drafter.hot_vocab``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

LINEAR_RE = r"(^|\.)(fc\d*|[a-z_]*proj[a-z_]*|w[123]|wq_[ab]|wkv|wo_[ab]|dense)\.weight$"
_EXPERT_PROJ_RE = re.compile(
    r"^(?P<base>(?:.+\.)?experts)\.(?P<idx>\d+)\.(?P<proj>w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$"
)
_EXPERT_PROJ_MAP = {
    "w1": "gate",
    "gate_proj": "gate",
    "w3": "up",
    "up_proj": "up",
    "w2": "down",
    "down_proj": "down",
}
PACKED_KINDS = ("t4", "t5", "t6")
KINDS = ("plain8",) + PACKED_KINDS
ROLE = "drafter"
HOT_VOCAB_RECORD = "hot_vocab"
FILE_EXT = ".fitq"


def _target_header(target):
    """(path, header dict, stored header text) of a target file / folder after header-level integrity checks."""
    from fitq.format import container as hx
    from fitq.format.codes import is_legacy
    p = hx.resolve_weights_path(target)
    if p.suffix != hx.FILE_EXT or not p.is_file():
        raise SystemExit(f"--target {target}: not a FITQ file ({hx.FILE_EXT}) or model folder")
    try:
        with open(p, "rb") as f:
            _, hdr, text = hx._read_prefix_header_text(f, p.stat().st_size, str(p))
        size = hx.expected_size(hdr)
        m = hdr["meta"]
        if is_legacy(m):
            sig = hashlib.sha256(hx.canonical_json({
                "meta": {k: v for k, v in m.items() if k != "signature"},
                "tensors": hdr["tensors"],
            }).encode()).hexdigest()
            ok = sig == m.get("signature")
        else:
            stored, sig = hx.stored_signature10(text)
            ok = sig == stored and m.get("weights_sha256") == hx.stored_weights_sha256(text)
    except (hx.HxFormatError, ValueError, KeyError) as e:
        raise SystemExit(f"--target {p}: not a readable FITQ header ({e})") from None
    if not ok or p.stat().st_size != size:
        raise SystemExit(
            f"--target {p}: signature / weights_sha256 or size does not match its header (a damaged or partial file)"
        )
    return p, hdr, text


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def target_identity(target, *, pin_target_weights: bool = False) -> dict:
    """Target identity for ``meta.drafter.target`` (SPEC §4.2.4).

    Always records required ``model_type`` and ``config_sha256`` so generic drafters pair with any
    FITQ quantization of the same base model. Includes optional ``weights_sha256`` only when
    ``pin_target_weights=True``.
    """
    from fitq.format import container as hx
    p, hdr, text = _target_header(target)
    model = hdr["meta"].get("model") or {}
    model_type = model.get("model_type")
    config_sha256 = model.get("config_sha256")
    if not isinstance(model_type, str) or not model_type:
        raise SystemExit(f"--target {p}: meta.model.model_type is missing (required by SPEC §4.2.4)")
    if not isinstance(config_sha256, str) or not _HEX64_RE.match(config_sha256):
        raise SystemExit(
            f"--target {p}: meta.model.config_sha256 is missing or not 64 lowercase hex digits (required by SPEC §4.2.4)"
        )
    ident: dict[str, str] = {"model_type": model_type, "config_sha256": config_sha256}
    if pin_target_weights:
        ident["weights_sha256"] = hx.stored_weights_sha256(text)
    return ident


def pairs(drafter, target) -> tuple[bool, str]:
    """(pairs, why) of a drafter file with a target file (SPEC §4.2.4).

    Generic drafters pair by required ``(model_type, config_sha256)``. When optional
    ``weights_sha256`` is also present on ``meta.drafter.target``, exact ``weights_sha256``
    equality is enforced as well.
    """
    from fitq.format import container as hx
    _, dh = hx.header(hx.resolve_weights_path(drafter))
    want = ((dh["meta"].get("drafter") or {}).get("target")) or {}
    if not isinstance(want, dict):
        return False, "meta.drafter.target is missing or not an object"
    w_type = want.get("model_type")
    w_cfg = want.get("config_sha256")
    if not isinstance(w_type, str) or not w_type:
        return False, "meta.drafter.target.model_type is missing or empty"
    if not isinstance(w_cfg, str) or not _HEX64_RE.match(w_cfg):
        return False, "meta.drafter.target.config_sha256 is missing or not 64 lowercase hex digits"

    _, th, text = _target_header(target)
    t_model = th["meta"].get("model") or {}
    t_type = t_model.get("model_type")
    t_cfg = t_model.get("config_sha256")
    if w_type != t_type:
        return False, f"model_type differs (drafter {w_type!r}, target {t_type!r})"
    if w_cfg != t_cfg:
        return False, f"config_sha256 differs (drafter {w_cfg[:16]}, target {str(t_cfg)[:16]})"

    if "weights_sha256" in want:
        w_sha = want["weights_sha256"]
        if not isinstance(w_sha, str) or not _HEX64_RE.match(w_sha):
            return False, "meta.drafter.target.weights_sha256 is not 64 lowercase hex digits"
        got = hx.stored_weights_sha256(text)
        if w_sha != got:
            return False, f"weights_sha256 differs (drafter {w_sha[:16]}, target {got[:16]})"
        return True, f"pinned: model_type={w_type}, config_sha256={w_cfg[:16]}, weights_sha256={got[:16]}"
    return True, f"generic: model_type={w_type}, config_sha256={w_cfg[:16]}"


def _split_pass_cpu(pm, X: "torch.Tensor", start: "torch.Tensor", end: "torch.Tensor | None", keep: int) -> "torch.Tensor":
    """Pure-torch CPU tail-biting beam pass for FITQ 1.0 V=4 split-trellis codes (t4 / t5 / t6)."""
    import torch
    from fitq.convert.enc.pmvit import M32, mul32
    sp = pm.split
    L, kS_c, f_bits, sc, delta = sp["L"], sp["kS_c"], sp["f_bits"], sp["sc"], sp["delta"]
    is_q2 = bool(sp.get("is_q2", 0))
    K0, K1 = sp["K0"], sp["K1"]
    LG = L - kS_c
    maskL, maskG = pm.maskL, pm.maskG
    R = 1 << kS_c
    c_max = 31 if is_q2 else 46
    c_vals = torch.arange(c_max, dtype=torch.float32)
    f_vals = torch.arange(1 << f_bits, dtype=torch.float32)
    q_grid = (sc * c_vals[:, None] + delta * f_vals[None, :] - float(pm.centre)) * float(pm.unit)  # [c_max, F]
    c_all = torch.arange(R, dtype=torch.long)
    B, n, _ = X.shape
    out = torch.empty(B, n, dtype=torch.int64)
    for b in range(B):
        diff = X[b, :, :, None, None] - q_grid[None, None, :, :]
        tab_err, tab_f = (diff * diff).min(dim=-1)  # [n, 4, c_max]
        kept = torch.tensor([int(start[b]) & maskG], dtype=torch.long)
        Mk = torch.zeros(1, dtype=torch.float32)
        eb = None if end is None else (int(end[b]) & maskG)
        hist = []
        for t in range(n):
            ph = t & 3
            s = ((kept[:, None] << kS_c) | c_all[None, :]) & maskL
            s_flat = s.reshape(-1)
            A = mul32(s_flat, K0[ph])
            cw = ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & M32
            if not is_q2:
                Bv = mul32(s_flat, K1[ph])
                cw = (cw + (Bv & 0x0F0F0F0F)) & M32
            step_e = (
                tab_err[t, 0, cw & 0xFF]
                + tab_err[t, 1, (cw >> 8) & 0xFF]
                + tab_err[t, 2, (cw >> 16) & 0xFF]
                + tab_err[t, 3, (cw >> 24) & 0xFF]
            )
            cand_cost = (Mk[:, None] + step_e.reshape(kept.shape[0], R)).reshape(-1)
            cand_u = s_flat & maskG
            cand_par = torch.arange(kept.shape[0], dtype=torch.long).repeat_interleave(R)
            if eb is not None:
                dd = n - 1 - t
                rem = LG - dd * kS_c
                if rem > 0:
                    cm = (1 << rem) - 1
                    ok = (cand_u & cm) == ((eb >> (dd * kS_c)) & cm)
                    cand_cost = torch.where(ok, cand_cost, torch.full_like(cand_cost, math.inf))
            fin = torch.isfinite(cand_cost).nonzero().flatten()
            if fin.numel() == 0:
                raise RuntimeError(f"{pm.name}: CPU split-trellis beam emptied at seq {b} step {t}")
            order = fin[torch.argsort(cand_cost[fin], stable=True)]
            seen_u: set[int] = set()
            sel: list[int] = []
            for idx_pos, uv in enumerate(cand_u[order].tolist()):
                if uv not in seen_u:
                    seen_u.add(uv)
                    sel.append(int(order[idx_pos]))
                    if len(sel) >= keep:
                        break
            sel_t = torch.tensor(sel, dtype=torch.long)
            kept = cand_u[sel_t]
            Mk = cand_cost[sel_t]
            hist.append((kept, cand_par[sel_t]))
        j = 0
        us = [0] * n
        for t in range(n - 1, -1, -1):
            idx_t, par_t = hist[t]
            us[t] = int(idx_t[j])
            j = int(par_t[j])
        g = int(start[b]) & maskG
        for t in range(n):
            st_c = ((g << kS_c) | (us[t] & (R - 1))) & maskL
            g = us[t]
            ph = t & 3
            st_t = torch.tensor(st_c, dtype=torch.long)
            A = int(mul32(st_t, K0[ph]))
            cw = ((A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)) & M32
            if not is_q2:
                Bv = int(mul32(st_t, K1[ph]))
                cw = (cw + (Bv & 0x0F0F0F0F)) & M32
            f0 = int(tab_f[t, 0, cw & 0xFF])
            f1 = int(tab_f[t, 1, (cw >> 8) & 0xFF])
            f2 = int(tab_f[t, 2, (cw >> 16) & 0xFF])
            f3 = int(tab_f[t, 3, (cw >> 24) & 0xFF])
            fp = f0 | (f1 << 4) | (f2 << 8) | (f3 << 12)
            out[b, t] = st_c | (fp << 32)
    return out


def _encode_split_cpu(pm, X: "torch.Tensor") -> "torch.Tensor":
    import torch
    from fitq.convert.enc.pmvit import M32
    if not bool(torch.isfinite(X).all()):
        raise RuntimeError(f"{pm.name}: non-finite targets (NaN / inf)")
    n = X.shape[1]
    h = n // 2
    z = torch.zeros(X.shape[0], dtype=torch.long)
    st1 = _split_pass_cpu(pm, torch.roll(X, h, dims=1), z, None, pm.keep)
    o = ((st1[:, h] & M32) >> pm.kS_c) & pm.maskG
    return _split_pass_cpu(pm, X, o, o, pm.keep)


def load_hot_vocab(path: Path | str, vocab_size: int | None = None):
    """Read and validate a ``uint32[K]`` hot-vocab binary file (K > 0, K % 128 == 0, unique ids < vocab_size)."""
    import torch
    from fitq.format.records import ExactTensor
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--hot-vocab {p}: file not found")
    raw = p.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise SystemExit(f"--hot-vocab {p}: byte length {len(raw)} is not a positive multiple of 4 (uint32)")
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint32).clone()
    K = int(t.numel())
    if K % 128 != 0:
        raise SystemExit(f"--hot-vocab {p}: count {K} is not a multiple of 128")
    t64 = t.to(torch.int64)
    if int(torch.unique(t64).numel()) != K:
        raise SystemExit(f"--hot-vocab {p}: duplicate token ids in hot vocabulary")
    if vocab_size is not None and int(t64.max()) >= vocab_size:
        raise SystemExit(f"--hot-vocab {p}: token id {int(t64.max())} >= vocab_size {vocab_size}")
    meta = dict(tensor=HOT_VOCAB_RECORD, count=K, sha256=hashlib.sha256(raw).hexdigest())
    return ExactTensor(name=HOT_VOCAB_RECORD, tensor=t, role=ROLE), meta


def rounded(
    name: str,
    W: "torch.Tensor",
    kind: str,
    rots,
    layer: int,
    choice=None,
    *,
    sign_key: str | None = None,
    emit_sign: bool = True,
):
    """(matrix record, sign record) of W [N, K]: rotated W U^T, rounded with H = I (no input statistics)."""
    import torch
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.format.records import PackedTensor, Plain8Tensor, SignVector
    N, K = W.shape
    if N % 16 or K % 16:
        raise SystemExit(
            f"{name}: shape [{N}, {K}] is not a multiple of 16 (a plain / packed matrix needs it); "
            f"exclude it with --linear-re to store it exact"
        )
    key = sign_key if sign_key is not None else f"DRAFT.in.{name.removesuffix('.weight')}"
    U = rots.get(key, K)
    si_key = key if U.b > 1 else None
    sv = SignVector(key=key, neg=(U.signs < 0).cpu(), block=U.b) if (U.b > 1 and emit_sign) else None
    Wr = U.fwd(W.to(rots.device).double()).float()
    if kind in PACKED_KINDS:
        assert choice is not None
        q = choice.quantizer(name)
        q.fit(Wr, None)
        q.fit_group(Wr, 0)
        if Wr.is_cuda:
            q.quantize(Wr, 0)
            st = q.last_states
        else:
            st = _encode_split_cpu(choice.pm, q._tiles(Wr / q.s))
        states = st.reshape(N // 16, K // 16, choice.nsteps).to(torch.int64).cpu()
        s = q.s.view(-1).to(torch.float16).cpu()
        rec = PackedTensor(
            name=name, layer=layer, shape=(N, K), code=choice.describe(), states=states, s_row=s,
            sign_in=si_key, rot_in=U.b, out_neg=None, rot_out=1, role=ROLE,
        )
        return rec, sv
    q = Plain8Quantizer(name)
    q.fit_group(Wr, 0)
    q.quantize(Wr, 0)
    u = q.last_u.to(torch.uint8).cpu()
    s = q.s.view(-1).to(torch.float16).cpu()
    rec = Plain8Tensor(
        u8=u, name=name, layer=layer, shape=(N, K), s_row=s,
        sign_in=si_key, rot_in=U.b, out_neg=None, rot_out=1, role=ROLE,
    )
    return rec, sv


def source_record(model: Path, ck, prefix: str) -> dict:
    from fitq.convert.ckpt import read_header
    from fitq.format import container as hx
    base_dir = model.parent if model.is_file() else model
    cfg = base_dir / "config.json"
    if cfg.is_file():
        raw = cfg.read_bytes()
        cfg_sha = hashlib.sha256(raw).hexdigest()
        cfg_doc = json.loads(raw)
    elif model.is_file():
        cfg_sha = None
        cfg_doc = {}
    else:
        raise SystemExit(f"{model}: no config.json")
    headers = {}
    for fn in sorted(set(ck.map.values())):
        h = read_header(base_dir / fn)
        headers[fn] = {k: {kk: v[kk] for kk in ("dtype", "shape", "data_offsets")} for k, v in sorted(h.items())}
    return dict(
        config_sha256=cfg_sha,
        config=cfg_doc,
        headers_sha256=hashlib.sha256(hx.canonical_json(headers).encode()).hexdigest(),
        prefix=prefix,
    )


def _collect_routed_experts(
    names: list[str],
    prefix: str,
    rx: re.Pattern,
) -> tuple[dict[str, list[dict[str, str]]], set[str]]:
    """Group per-expert 2-D MoE triplets (gate/up/down) matched by ``rx`` for fused conversion."""
    raw: dict[str, dict[int, dict[str, str]]] = {}
    for k in names:
        m = _EXPERT_PROJ_RE.match(k)
        if not m:
            continue
        base = m.group("base")
        idx = int(m.group("idx"))
        role = _EXPERT_PROJ_MAP[m.group("proj")]
        slot = raw.setdefault(base, {}).setdefault(idx, {})
        if role in slot:
            raise ValueError(f"{base}.{idx}: duplicate {role} projection ({slot[role]} vs {k})")
        slot[role] = k

    fused: dict[str, list[dict[str, str]]] = {}
    consumed: set[str] = set()
    for base in sorted(raw):
        by_idx = raw[base]
        all_keys = [k for slot in by_idx.values() for k in slot.values()]
        matched = [bool(rx.search(k[len(prefix):])) for k in all_keys]
        if not any(matched):
            continue
        if not all(matched):
            skipped = sorted(k for k, ok in zip(all_keys, matched) if not ok)
            raise ValueError(
                f"{base}: --linear-re partially matches routed experts (excluded {skipped[:3]}); "
                f"match all gate/up/down projections or exclude the whole group"
            )
        indices = sorted(by_idx)
        if indices != list(range(len(indices))):
            raise ValueError(
                f"{base}: routed expert indices are not contiguous 0..{len(indices) - 1} "
                f"(got {indices[:5]}..{indices[-1]})"
            )
        ordered: list[dict[str, str]] = []
        for e in indices:
            slot = by_idx[e]
            missing = sorted({"gate", "up", "down"} - set(slot))
            if missing:
                raise ValueError(f"{base}.{e}: incomplete routed expert triplet (missing {', '.join(missing)})")
            ordered.append(slot)
            consumed.update(slot.values())
        fused[base] = ordered
    return fused, consumed


def convert(
    model,
    target,
    out,
    linear: str = "plain8",
    prefix: str = "",
    linear_re: str = LINEAR_RE,
    seed: int = 0,
    rot_in_max: int | None = None,
    fmt: str = "1.0",
    log=print,
    converter: dict | None = None,
    effort: str | None = None,
    device: str = "auto",
    hot_vocab: str | Path | None = None,
    pin_target_weights: bool = False,
    tp_safe: int = 1,
) -> dict:
    """Write a FITQ 1.0 drafter file ``out``; returns ``hxfile`` result dict."""
    import torch
    from fitq.convert.ckpt import Checkpoint
    from fitq.convert.runtime.version import version as converter_version
    from fitq.format import codes as _codes
    from fitq.format import container as hx
    from fitq.format.codes import CodeChoice, code_set, set_snapshot
    from fitq.format.hadamard import Rotations, validate_tp_safe
    from fitq.format.records import ExactTensor

    tp_safe = validate_tp_safe(tp_safe)

    if linear == "plain6":
        raise SystemExit("--linear plain6 is retired in FITQ 1.0; use plain8, t4, t5 or t6")
    if linear not in KINDS:
        raise SystemExit(
            f"--linear {linear}: expected one of {' / '.join(KINDS)} "
            f"(other packed codes need input statistics from target taps)"
        )
    if fmt != "1.0":
        raise SystemExit(f"--format {fmt}: FITQ 1.0 drafters require --format 1.0")
    if device == "auto":
        dev = "cuda" if (linear in PACKED_KINDS and torch.cuda.is_available()) else "cpu"
    elif device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        dev = device
    else:
        raise SystemExit(f"--device {device}: auto, cpu or cuda")

    old_snap = _codes.SNAPSHOT
    set_snapshot(code_set(fmt))
    try:
        raw_model = Path(str(model)).expanduser()
        if raw_model.is_file() or raw_model.is_dir():
            model = raw_model
        else:
            from fitq.plan import PlanError, resolve_model_dir
            try:
                model = resolve_model_dir(model)
            except PlanError as e:
                raise SystemExit(str(e)) from None
        out_raw = Path(out)
        if out_raw.name.endswith(FILE_EXT):
            out = out_raw
            out_is_folder = False
            if out.exists():
                raise SystemExit(f"{out} exists; never overwritten")
        else:
            out_is_folder = True
            if out_raw.exists():
                raise SystemExit(f"{out_raw} exists; never overwritten")
            out = out_raw / f"drafter{FILE_EXT}"
        ident = target_identity(target, pin_target_weights=pin_target_weights)
        ck = Checkpoint(model)
        src_rec = source_record(model, ck, prefix)
        hv_rec, hv_meta = None, None
        if hot_vocab is not None:
            cfg_doc = src_rec.get("config") or {}
            vocab_sz = cfg_doc.get("vocab_size")
            if vocab_sz is None and isinstance(cfg_doc.get("text_config"), dict):
                vocab_sz = cfg_doc["text_config"].get("vocab_size")
            if vocab_sz is None:
                _, thdr, _ = _target_header(target)
                tensors_map = thdr.get("tensors") or {}
                if isinstance(tensors_map, dict):
                    emb_vocab = None
                    for tname, tinfo in tensors_map.items():
                        if not isinstance(tinfo, dict):
                            continue
                        sh = tinfo.get("shape")
                        if not (isinstance(sh, list) and sh):
                            continue
                        role = tinfo.get("role")
                        if role == "head" or str(tname).endswith("lm_head.weight"):
                            vocab_sz = int(sh[0])
                            break
                        if emb_vocab is None and (role == "embedding" or str(tname).endswith("embed_tokens.weight")):
                            emb_vocab = int(sh[0])
                    if vocab_sz is None:
                        vocab_sz = emb_vocab
            hv_rec, hv_meta = load_hot_vocab(hot_vocab, int(vocab_sz) if vocab_sz is not None else None)
        names = sorted(k for k in ck.map if k.startswith(prefix))
        if not names:
            raise SystemExit(f"{model}: no tensor under prefix {prefix!r}")
        rx = re.compile(linear_re)
        fused_experts, expert_keys = _collect_routed_experts(names, prefix, rx)
        if prefix:
            if (
                fused_experts
                and not any(k.startswith(prefix + "layers.") for k in names)
                and any(re.match(rf"^{re.escape(prefix)}\d+\.", k) for k in names)
            ):
                layer_prefix = prefix
            else:
                layer_prefix = prefix + "layers."
            emb_name = prefix + "embed_tokens.weight"
            head_name = prefix + "lm_head.weight"
        else:
            if any(k.startswith("model.language_model.layers.") for k in names):
                base_pfx = "model.language_model."
            elif any(k.startswith("language_model.model.layers.") for k in names):
                base_pfx = "language_model.model."
            elif any(k.startswith("model.layers.") for k in names):
                base_pfx = "model."
            else:
                base_pfx = ""
            layer_prefix = base_pfx + "layers."
            emb_name = base_pfx + "embed_tokens.weight"
            head_name = (
                "language_model.lm_head.weight"
                if any(k == "language_model.lm_head.weight" for k in names)
                else "lm_head.weight"
            )
        experts_mod = "mlp.experts"
        if fused_experts:
            lp_re = re.compile(rf"^{re.escape(layer_prefix)}\d+\.(.+)$")
            mods = {m.group(1) for base in fused_experts if (m := lp_re.match(base))}
            if len(mods) == 1:
                experts_mod = next(iter(mods))
        file_names = hx.Names(layer_prefix, experts_mod, emb_name, head_name)
        eff_rot_in_max = 1 if (rot_in_max is None and linear == "plain8") else rot_in_max
        rots = Rotations(seed, dev, eff_rot_in_max, None, tp_div=tp_safe)
        choice = CodeChoice(linear, effort=effort, snapshot=fmt) if linear in PACKED_KINDS else None
        recs, nlin, nexact = [], 0, 0
        for k in names:
            if k in expert_keys:
                continue
            t = ck.get(k)
            if t.dim() == 2 and rx.search(k[len(prefix):]):
                if t.shape[0] % 16 != 0 or t.shape[1] % 16 != 0:
                    log(f"drafter: kept exact (shape not divisible by 16): {k} {list(t.shape)}")
                    recs.append(ExactTensor(name=k, tensor=t, role=ROLE))
                    nexact += 1
                    continue
                rec, sv = rounded(k, t.float(), linear, rots, file_names.layer_of(k), choice=choice)
                recs.append(rec)
                if sv is not None:
                    recs.append(sv)
                nlin += 1
            else:
                recs.append(ExactTensor(name=k, tensor=t, role=ROLE))
                nexact += 1
        for base, experts in fused_experts.items():
            gu_sign_key = f"DRAFT.in.{base}.gate_up"
            exp_shape: tuple[int, int] | None = None
            for e, slot in enumerate(experts):
                w_gate = ck.get(slot["gate"])
                w_up = ck.get(slot["up"])
                w_down = ck.get(slot["down"])
                if w_gate.dim() != 2 or w_up.dim() != 2 or w_down.dim() != 2:
                    raise ValueError(
                        f"{base}.{e}: routed expert weights must be 2-D "
                        f"(got gate={tuple(w_gate.shape)}, up={tuple(w_up.shape)}, down={tuple(w_down.shape)})"
                    )
                I, D = int(w_gate.shape[0]), int(w_gate.shape[1])
                if tuple(w_up.shape) != (I, D) or tuple(w_down.shape) != (D, I):
                    raise ValueError(
                        f"{base}.{e}: routed expert shape mismatch "
                        f"(gate={tuple(w_gate.shape)}, up={tuple(w_up.shape)}, down={tuple(w_down.shape)})"
                    )
                if exp_shape is None:
                    if I % 16 or D % 16:
                        raise ValueError(f"{base}.{e}: routed expert shape [{I}, {D}] must be a multiple of 16")
                    exp_shape = (I, D)
                elif (I, D) != exp_shape:
                    raise ValueError(f"{base}.{e}: routed expert shape [{I}, {D}] != layer shape {list(exp_shape)}")
                gu_name = f"{base}.{e}.gate_up"
                dn_name = f"{base}.{e}.down"
                layer_id = file_names.layer_of(gu_name)
                w_gu = torch.cat([w_gate.float(), w_up.float()], dim=0)
                del w_gate, w_up
                rec_gu, sv_gu = rounded(
                    gu_name, w_gu, linear, rots, layer_id, choice=choice,
                    sign_key=gu_sign_key, emit_sign=(e == 0),
                )
                del w_gu
                recs.append(rec_gu)
                if sv_gu is not None:
                    recs.append(sv_gu)
                rec_dn, sv_dn = rounded(dn_name, w_down.float(), linear, rots, layer_id, choice=choice)
                del w_down
                recs.append(rec_dn)
                if sv_dn is not None:
                    recs.append(sv_dn)
                nlin += 2
        if not nlin:
            raise SystemExit(
                f"--linear-re {linear_re!r} matches no 2-D tensor under {prefix!r}: nothing would be rounded"
            )
        if hv_rec is not None:
            recs.append(hv_rec)
        drafter_meta = dict(target=ident, source=src_rec, linear=linear, linear_re=linear_re, statistics=None)
        if choice is not None:
            drafter_meta["effort"] = choice.effort
        if tp_safe > 1:
            drafter_meta["tp_safe"] = tp_safe
        if hv_meta is not None:
            drafter_meta["hot_vocab"] = hv_meta
        meta = dict(
            converter=converter or converter_version(),
            partial=None,
            drafter=drafter_meta,
            rotation={"rht": eff_rot_in_max != 1, "had_block_in": eff_rot_in_max, "had_block_out": None},
            seeds={"rotation": seed},
            snapshot=fmt,
            names=file_names.as_dict(),
        )
        if out_is_folder:
            out.parent.mkdir(parents=True, exist_ok=True)
        res = hx.write(out, recs, meta, spool_dir=out.resolve().parent)
        if out_is_folder:
            from fitq.convert.runtime.atomic import atomic_write_text
            h = hashlib.sha256()
            with open(out, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            atomic_write_text(out.with_name(out.name + ".sha256"), f"{h.hexdigest()}  {out.name}\n")
        hv_note = f", hot_vocab={hv_meta['count']}" if hv_meta is not None else ""
        tgt_meta = meta["drafter"]["target"]
        pin_note = f" weights_sha256={tgt_meta['weights_sha256'][:16]}" if "weights_sha256" in tgt_meta else " (generic)"
        log(
            f"drafter: {nlin + nexact} tensors ({nlin} {linear}, {nexact} exact{hv_note}) -> {out} "
            f"({res['file_bytes']} bytes), for target {tgt_meta['model_type']} "
            f"config_sha256={tgt_meta['config_sha256'][:16]}{pin_note}"
        )
        return res
    finally:
        set_snapshot(old_snap)
        from fitq.convert.enc.pmvit import clear_workspaces
        clear_workspaces()


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fitq drafter", description=__doc__.split("\n")[0])
    g_core = ap.add_argument_group("Core")
    g_core.add_argument("--model", required=True, help="drafter checkpoint dir, standalone .safetensors file, or target dir with --prefix")
    g_core.add_argument("--target", required=True, help="target FITQ file (or model folder) this drafter pairs with")
    g_core.add_argument("--out", required=True, help=f"output drafter folder or {FILE_EXT} file")
    g_core.add_argument("--linear", default="plain8", choices=KINDS, help="linear weight code: plain8 (default, unrotated) | t6 | t5 | t4")
    g_core.add_argument("--hot-vocab", default=None, help="optional uint32[K] (K %% 128 == 0) hot-vocab binary file to embed")

    g_adv = ap.add_argument_group("Advanced")
    g_adv.add_argument("--effort", default=None, help="code effort for packed drafters (e.g. 1x, 2x, keep1024)")
    g_adv.add_argument("--prefix", default="", help="built-in drafter: only tensors whose name starts with PREFIX")
    g_adv.add_argument("--linear-re", default=LINEAR_RE, help="regex for 2D matrices (after PREFIX) stored in --linear")
    g_adv.add_argument("--format", default="1.0", choices=("1.0",), help="FITQ container format (default: 1.0)")
    g_adv.add_argument("--seed", type=int, default=0)
    g_adv.add_argument(
        "--rot-in-max",
        type=int,
        default=None,
        help="cap input Hadamard block size (default: 1 unrotated for plain8; largest power-of-2 divisor of K for t4/t5/t6)",
    )
    g_adv.add_argument(
        "--tp-safe",
        type=int,
        default=1,
        help="cap column-sharded input Hadamard blocks to divide K // N (default: 1)",
    )
    g_adv.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    g_adv.add_argument(
        "--pin-target-weights",
        action="store_true",
        help="Pin meta.drafter.target.weights_sha256 to this exact quantized target (default: generic model_type + config_sha256 pairing)",
    )
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    from fitq.format.blockfp import BlockFPError
    from fitq.format.container import HxFormatError
    try:
        convert(
            a.model, a.target, a.out, a.linear, a.prefix, a.linear_re, a.seed, a.rot_in_max, a.format,
            effort=a.effort, device=a.device, hot_vocab=a.hot_vocab, pin_target_weights=a.pin_target_weights,
            tp_safe=a.tp_safe,
        )
    except (FileNotFoundError, ValueError, re.error, HxFormatError, BlockFPError, OSError) as exc:
        print(f"fitq drafter: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(f"fitq drafter: {exc.code}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
