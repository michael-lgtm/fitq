# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Single source of truth for FITQ disk size, GPU VRAM, KV cache, per-user state, drafter footprint,
and upfront conversion-time RAM/VRAM estimation.

Every VRAM/KV calculation across ``fitq plan``, ``fitq quantize``, ``fitq verify``,
and ``fitq.budget.automap`` delegates here so disk size, text-only GPU VRAM,
sliding-window rings, replicated vs sharded multi-GPU KV, and per-user state never drift.

Key invariants:
  - Weight sizes are ALWAYS computed from tensor shapes and target FITQ storage kind/width
    (never assuming source checkpoint weights are 2-byte BF16 — works for FP8 / NVFP4 / MXFP8 sources).
  - ``int8row`` embeddings stay 1x compressed in VRAM on all CUDA and Metal loaders
    (1 byte/weight + 2 bytes/row fp16 scale — NOT widened to 2x BF16).
  - On-disk size includes vision (when ``--vision int8|exact``) and MTP (when ``--mtp keep``);
    text-only GPU VRAM excludes host-side / vision tensors unless ``include_vision_vram=True``.
  - Sliding-window attention (SWA) caches allocate ``window + prompt_rows - 1`` slots per active user
    in TensorFold (``prompt_rows = 512`` on ``<= 32 GiB`` VRAM, ``2048`` on ``> 32 GiB`` VRAM).
  - Multi-GPU KV shards as ``kv_gib / cards`` for GQA (``kv_replicated=False``) and stays full
    ``kv_gib`` on every card for MLA (``kv_replicated=True``).
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import re
from typing import Any

GIB = 2 ** 30
MIB = 2 ** 20
GB = 10 ** 9

# Bytes per element for checkpoint source dtypes (used ONLY for exact/unquantized tensors).
SOURCE_DTYPE_BYTES: dict[str, float] = {
    "BF16": 2.0,
    "F16": 2.0,
    "F32": 4.0,
    "F64": 8.0,
    "I64": 8.0,
    "I32": 4.0,
    "I16": 2.0,
    "I8": 1.0,
    "U8": 1.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "E4M3": 1.0,
    "E5M2": 1.0,
    "FP8": 1.0,
    "NVFP4": 0.5625,  # 4-bit payload + E4M3 scale per 16 elements
    "FP4": 0.5,
    "BOOL": 1.0,
}

# Bytes per stored KV value by canonical KV dtype.
KV_VALUE_BYTES: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "f16": 2.0,
    "q8": 1.0625,    # int8 payload + fp16 scale per 32-element block
    "int8": 1.0625,
    "fp8": 1.0,
}

_SIZE_RX = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(tib|tb|t|gib|gb|g|mib|mb|m|kib|kb|k|b)?\s*$", re.IGNORECASE)
_CTX_RX = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(k|m)?\s*$", re.IGNORECASE)

# Default TensorFold CUDA/Metal runtime overhead + prompt-batch scratch.
# Real non-reserve GPU overhead (CUDA init/ECC + load_overhead + runtime tables) is ~2.40 GiB generic
# (~2.65 GiB with prompt_rows=512 on 24-32 GiB GPUs, ~3.40-4.19 GiB with prompt_rows=2048 on 64 GiB GPUs).
DEFAULT_RUNTIME_BASE_GIB = 2.40     # CUDA context + ECC/driver + load overhead base
DEFAULT_PROMPT_SCRATCH_PER_ROW_MIB = 0.50  # ~256 MiB at prompt_rows=512, ~1024 MiB at prompt_rows=2048


# ---------------------------------------------------------------------------------------------------- parsers
def parse_size_bytes(raw: str | int | float, *, default_unit: str = "gib", binary_units: bool = False) -> int:
    """Parse a human size string (e.g. '24GB', '24GiB', '2.0GB', '512MiB', or bare number) to bytes.

    When ``binary_units=True`` (used for GPU VRAM/RAM flags like ``--vram 48GB``), ``KB/MB/GB/TB`` are
    interpreted as binary powers of 1024 (matching how GPU vendors size VRAM: a 24 GB GPU has 24 GiB = 24,576 MiB).
    """
    if isinstance(raw, bool):
        raise ValueError(f"invalid size: {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
        unit = default_unit.lower()
    else:
        m = _SIZE_RX.match(str(raw))
        if not m:
            raise ValueError(f"invalid size {raw!r}: expected number with optional unit (GB, GiB, MB, MiB, TB, TiB)")
        val = float(m.group(1))
        unit = (m.group(2) or default_unit).lower()
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"size must be finite and >= 0, got {raw!r}")
    if binary_units:
        mult = {
            "b": 1.0,
            "k": 1024.0,
            "kb": 1024.0,
            "kib": 1024.0,
            "m": float(MIB),
            "mb": float(MIB),
            "mib": float(MIB),
            "g": float(GIB),
            "gb": float(GIB),
            "gib": float(GIB),
            "t": float(2 ** 40),
            "tb": float(2 ** 40),
            "tib": float(2 ** 40),
        }[unit]
    else:
        mult = {
            "b": 1.0,
            "k": 1e3,
            "kb": 1e3,
            "kib": 1024.0,
            "m": 1e6,
            "mb": 1e6,
            "mib": float(MIB),
            "g": float(GB),
            "gb": float(GB),
            "gib": float(GIB),
            "t": 1e12,
            "tb": 1e12,
            "tib": float(2 ** 40),
        }[unit]
    return int(round(val * mult))


def parse_gib(raw: str | int | float, *, default_unit: str = "gib") -> float:
    """Parse a human size string into GiB (2^30 bytes). Bare numbers default to ``default_unit``."""
    return parse_size_bytes(raw, default_unit=default_unit) / float(GIB)


def parse_vram_gib(raw: str | int | float) -> float:
    """Parse a GPU VRAM/RAM budget string into GiB (treating '48G', '48GB', and '48GiB' as 48 GiB)."""
    return parse_size_bytes(raw, default_unit="gib", binary_units=True) / float(GIB)


def parse_vram_spec(raw: str | int | float | list[float] | tuple[float, ...]) -> list[float]:
    """Parse scalar or comma-separated per-card ``--vram`` spec into a list of positive GiB values."""
    if isinstance(raw, (list, tuple)):
        vals = [parse_vram_gib(x) for x in raw]
    elif isinstance(raw, str) and "," in raw:
        parts = [tok.strip() for tok in raw.split(",")]
        if not parts or any(not tok for tok in parts):
            raise ValueError(f"invalid --vram list {raw!r}: empty card entry")
        vals = [parse_vram_gib(tok) for tok in parts]
    else:
        vals = [parse_vram_gib(raw)]
    if not vals or any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError(f"--vram values must be finite and > 0, got {raw!r}")
    return vals


def is_asymmetric_vram(vram_per_card: list[float] | tuple[float, ...] | None) -> bool:
    """Return True when ``vram_per_card`` has >= 2 cards with distinct VRAM capacities."""
    return bool(
        vram_per_card is not None
        and len(vram_per_card) > 1
        and (max(float(v) for v in vram_per_card) - min(float(v) for v in vram_per_card)) > 1e-6
    )


def parse_context(raw: str | int) -> int:
    """Parse a context length such as '4096', '4k', '128k', '1M' into an exact token count."""
    if isinstance(raw, bool):
        raise ValueError(f"invalid context length: {raw!r}")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"context length must be > 0, got {raw}")
        return raw
    m = _CTX_RX.match(str(raw))
    if not m:
        raise ValueError(f"invalid context length {raw!r}: expected integer or suffix k/M (e.g. 128k, 1M)")
    val = float(m.group(1))
    suf = (m.group(2) or "").lower()
    mult = {"": 1, "k": 1024, "m": 1024 * 1024}[suf]
    out = int(round(val * mult))
    if out <= 0:
        raise ValueError(f"context length must be > 0, got {raw!r}")
    return out


def normalize_kv_dtype(kv_dtype: str) -> str:
    """Normalize KV cache dtype aliases to canonical keys ('bf16', 'q8', 'fp8')."""
    lo = str(kv_dtype).strip().lower()
    if lo in ("bf16", "fp16", "f16"):
        return "bf16"
    if lo in ("q8", "int8"):
        return "q8"
    if lo == "fp8":
        return "fp8"
    raise ValueError(f"unsupported kv_dtype {kv_dtype!r}: expected bf16 | q8 | fp8")


def kv_bytes_per_value(kv_dtype: str, overrides: dict[str, float] | None = None) -> float:
    """Return bytes per stored KV value for ``kv_dtype``."""
    lo = str(kv_dtype).strip().lower()
    if overrides:
        if lo in overrides and overrides[lo] is not None:
            return float(overrides[lo])
        alt = {"q8": "int8", "int8": "q8", "fp16": "bf16"}.get(lo)
        if alt and alt in overrides and overrides[alt] is not None:
            return float(overrides[alt])
    if lo in KV_VALUE_BYTES:
        return KV_VALUE_BYTES[lo]
    raise ValueError(f"unsupported kv_dtype {kv_dtype!r}: expected one of {sorted(KV_VALUE_BYTES)}")


# ---------------------------------------------------------------------------------------------------- tensor sizing
def tensor_storage_bytes(
    shape: list[int] | tuple[int, ...],
    kind: str,
    *,
    bits: float | None = None,
    dtype: str = "BF16",
    include_signs: bool = False,
) -> int:
    """Exact FITQ 1.0 storage bytes computed strictly from tensor ``shape`` and target ``kind`` / ``bits``.

    Never assumes the source checkpoint is BF16 (so FP8 / NVFP4 / MXFP8 checkpoints size identically to BF16).
    """
    if not shape:
        return 0
    numel = math.prod(int(d) for d in shape)
    if numel <= 0:
        return 0
    out_rows = (int(shape[0]) * int(shape[1])) if len(shape) == 3 else (int(shape[0]) if len(shape) >= 2 else 0)
    in_cols = int(shape[-1]) if len(shape) >= 2 else 0

    if kind == "int8row":
        # 1 byte/weight + fp16 per-row scale (both on-disk and in GPU VRAM)
        return numel + out_rows * 2
    if kind == "plain8":
        base = numel + out_rows * 2
        if include_signs and in_cols > 0:
            base += (in_cols + 7) // 8
        return base
    if kind == "packed":
        if bits is None or not math.isfinite(float(bits)) or float(bits) <= 0:
            raise ValueError(f"packed tensor requires positive bits, got {bits!r}")
        base = int(math.ceil(numel * (float(bits) / 8.0))) + out_rows * 2
        if include_signs and in_cols > 0:
            base += (in_cols + 7) // 8
        return base
    if kind == "exact":
        return int(math.ceil(numel * SOURCE_DTYPE_BYTES.get(str(dtype).upper(), 2.0)))
    raise ValueError(f"unknown storage kind {kind!r}")


def is_vision_name(name: str, role: str | None = None) -> bool:
    if role == "vision":
        return True
    lo = name.lower()
    return (
        lo.startswith(("model.visual.", "visual.", "vision_tower.", "model.vision_tower.",
                       "model.vision_adapter.", "model.vision_projection.",
                       "multi_modal_projector.", "model.multi_modal_projector."))
        or ".visual." in lo
        or ".vision_tower." in lo
        or ".multi_modal_projector." in lo
    )


def card_tensor_bytes(
    name: str,
    entry: dict,
    part_bytes: int,
    st: Any,
    *,
    include_vision_vram: bool = False,
) -> int:
    """GPU VRAM bytes for one FITQ tensor record under current CUDA/Metal loaders.

    Fixes A2: ``int8row`` embeddings stay 1x compressed in VRAM (``part_bytes``, i.e. 1 B/weight + fp16 scale/row),
    NOT doubled to 2x BF16.
    Host-side tensors (n-gram tables, omitted/off-card MTP, vision) contribute 0 to text-only GPU VRAM unless
    ``include_vision_vram=True`` for vision tensors. When ``include_vision_vram=True``, ``int8row`` vision weights
    expand to 2x BF16 in GPU VRAM (TensorFold's ``dequantInt8RowToBf16`` loader).
    """
    role = entry.get("role")
    is_vis = is_vision_name(name, role)
    if st is not None and st.host_side(name):
        if include_vision_vram and is_vis:
            if entry.get("kind") == "int8row" and "shape" in entry:
                return tensor_storage_bytes(entry["shape"], "exact", dtype="BF16")
            return int(part_bytes)
        return 0
    if is_vis:
        if not include_vision_vram:
            return 0
        if entry.get("kind") == "int8row" and "shape" in entry:
            return tensor_storage_bytes(entry["shape"], "exact", dtype="BF16")
        return int(part_bytes)
    # int8row embeddings (and every other card-resident tensor) stay at their stored compressed bytes in VRAM.
    if entry.get("kind") == "int8row" and part_bytes <= 0 and "shape" in entry:
        return tensor_storage_bytes(entry["shape"], "int8row")
    return int(part_bytes)


# ---------------------------------------------------------------------------------------------------- engine KV & state
def prompt_rows_for_vram(vram_gib: float | None) -> int:
    """TensorFold default prompt_rows tile size: 512 on <= 32 GiB VRAM, 2048 on > 32 GiB VRAM."""
    if vram_gib is not None and float(vram_gib) <= 32.0:
        return 512
    return 2048


def swa_ring_slots(window: int, prompt_rows: int) -> int:
    """Actual sliding-window ring buffer capacity per active sequence: ``window + prompt_rows - 1``."""
    return int(window) + max(1, int(prompt_rows)) - 1


def runtime_scratch_gib(prompt_rows: int = 512, base_gib: float = DEFAULT_RUNTIME_BASE_GIB) -> float:
    """Estimated CUDA/Metal runtime context + load overhead + prompt-batch activation workspace in GiB."""
    return float(base_gib) + (int(prompt_rows) * DEFAULT_PROMPT_SCRATCH_PER_ROW_MIB) / 1024.0


def resolve_runtime_base_gib(
    kv_spec: dict | None,
    vram_per_card_gib: float | None = None,
    explicit: float | None = None,
) -> float:
    """Resolve non-reserve CUDA/runtime base overhead in GiB (P1-1).

    Uses ``explicit`` when passed, else ``st.memory``'s ``card_gib - card_after_load_gib + load_overhead_gib``
    (recorded on ``kv_spec['runtime_base_gib']``) for ``> 32 GiB`` cards (or unspecified VRAM), falling back
    to ``DEFAULT_RUNTIME_BASE_GIB`` (``2.40 GiB``) for ``<= 32 GiB`` cards or generic models.
    """
    if explicit is not None:
        return float(explicit)
    if kv_spec and kv_spec.get("runtime_base_gib") is not None:
        if vram_per_card_gib is None or float(vram_per_card_gib) > 32.0:
            return max(DEFAULT_RUNTIME_BASE_GIB, float(kv_spec["runtime_base_gib"]))
    return DEFAULT_RUNTIME_BASE_GIB


def _applications_map(m: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for a in m.get("applications") or []:
        lo, hi = a["layers"]
        for l in range(int(lo), int(hi) + 1):
            if l in out:
                raise SystemExit(f"model.applications: layer {l} named twice")
            out[l] = int(a["count"])
    return out


def kv_caches_gib(
    m: dict,
    fmt: str,
    tokens: float,
    seqs: int,
    *,
    prompt_rows: int | None = None,
) -> tuple[float, list[dict]]:
    """Conversation memory (GiB) of ``model.kv_caches`` for ``tokens`` total tokens over ``seqs`` sequences.

    For sliding-window entries (``window is not None``):
      - When ``prompt_rows`` is given (or ``c.get('prompt_rows')`` / ``m.get('ring_prompt_rows')`` is set),
        models the actual TensorFold ring buffer: ``window + prompt_rows - 1`` slots per sequence.
      - When ``prompt_rows`` is None (theoretical / legacy preset mode), uses ``min(tokens / seqs, window)``.
    """
    vb_map = m.get("kv_value_bytes") or {}
    vb = vb_map.get(fmt)
    if vb is None:
        alt = {"q8": "int8", "int8": "q8", "fp16": "bf16"}.get(fmt)
        if alt is not None:
            vb = vb_map.get(alt)
    if vb is None:
        raise SystemExit(
            f"fit: model.kv_caches needs model.kv_value_bytes[{fmt!r}] "
            f"(bytes per stored value in that format; has {m.get('kv_value_bytes')})"
        )
    apps = _applications_map(m)
    seqs_i = max(1, int(seqs))
    ctx = float(tokens) / float(seqs_i)
    default_pr = prompt_rows if prompt_rows is not None else m.get("ring_prompt_rows")
    tot = 0.0
    rows: list[dict] = []
    for c in m["kv_caches"]:
        n = int(c["caches"]) if ("caches" in c and not c.get("layers")) else sum(apps.get(int(l), 1) for l in c["layers"])
        win = c.get("window")
        if win is None:
            held = ctx
        else:
            pr = c.get("prompt_rows", default_pr)
            if pr is not None:
                held = float(swa_ring_slots(int(win), int(pr)))
            else:
                held = min(ctx, float(win))
        b = n * float(c["values_per_token"]) * float(vb) * held * seqs_i
        rows.append({
            "name": c["name"],
            "caches": n,
            "window": win,
            "tokens_per_seq": held,
            "gib": b / float(GIB),
        })
        tot += b
    return tot / float(GIB), rows


_LINEAR_ATTN_CONFIG_KEYS: tuple[str, ...] = (
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)
_SSM_CONFIG_KEYS: tuple[str, ...] = (
    "state_size",
    "ssm_state_size",
    "d_state",
    "mamba_d_inner",
    "ssm_d_inner",
)


def _is_recurrent_layer_type(lt: Any, extra_types: frozenset[str] = frozenset()) -> bool:
    s = str(lt).lower()
    if s in extra_types:
        return True
    return any(tok in s for tok in ("linear", "recurrent", "ssm", "mamba", "deltanet", "kda"))


def _module_spec_present(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ValueError):
        return False


def has_linear_attention_layers(st: Any = None, cfg_json: dict | None = None) -> bool:
    """Return True if declarative model settings or ``config.json`` indicate linear-attention/DeltaNet/KDA/Mamba layers."""
    mem = (getattr(st, "memory", None) if st is not None else None) or {}
    extra_rec_lt = frozenset(str(x).lower() for x in (mem.get("recurrent_layer_types") or ()))

    if isinstance(cfg_json, dict):
        tc_key = (getattr(st, "arch", None) or {}).get("text_config") if st is not None else None
        if tc_key and isinstance(cfg_json.get(tc_key), dict):
            tc = cfg_json[tc_key]
        else:
            tc = next(
                (cfg_json[k] for k in ("text_config", "llm_config", "language_config") if isinstance(cfg_json.get(k), dict)),
                cfg_json,
            )
        if isinstance(tc, dict):
            ltypes = tc.get("layer_types")
            if isinstance(ltypes, list) and ltypes:
                return any(_is_recurrent_layer_type(lt, extra_rec_lt) for lt in ltypes)
            if any(tc.get(k) is not None for k in (*_LINEAR_ATTN_CONFIG_KEYS, *_SSM_CONFIG_KEYS)):
                return True

    if st is not None:
        arch_lt = (getattr(st, "arch", None) or {}).get("layer_types") or {}
        if any(_is_recurrent_layer_type(k, extra_rec_lt) for k in arch_lt):
            return True
        if extra_rec_lt:
            return True
    return False


def linear_attention_dependency_warning(st: Any = None, cfg_json: dict | None = None) -> str | None:
    """Return a 1-line advisory if a linear-attention/SSM/short-conv model is missing ``fla`` or ``causal_conv1d``."""
    from fitq.convert.runtime.ux import format_fast_kernel_speedup_tip

    return format_fast_kernel_speedup_tip(st=st, cfg_json=cfg_json)


def _estimate_recurrent_state_gib_per_seq(
    tc: dict,
    n_layers: int,
    layer_types: list,
    *,
    recurrent_layer_types: tuple[str, ...] = (),
) -> float:
    """Estimate per-sequence FP32 recurrent + BF16 conv1d state (GiB) from declarative layer types and structural config keys."""
    if n_layers <= 0:
        return 0.0
    extra_lt = frozenset(str(x).lower() for x in recurrent_layer_types)
    has_linear_attn_keys = any(
        tc.get(k) is not None for k in ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
    )
    has_ssm_keys = any(tc.get(k) is not None for k in _SSM_CONFIG_KEYS)
    if layer_types:
        n_lin = sum(1 for lt in layer_types if _is_recurrent_layer_type(lt, extra_lt))
    elif has_linear_attn_keys or has_ssm_keys:
        n_lin = n_layers
    else:
        n_lin = 0
    if n_lin <= 0:
        return 0.0

    hidden = int(tc.get("hidden_size") or tc.get("d_model") or 0)
    use_linear_attn = (
        has_linear_attn_keys
        or (not has_ssm_keys and any("linear" in str(lt).lower() for lt in layer_types))
    )
    if use_linear_attn and not has_ssm_keys:
        n_v_heads = int(tc.get("linear_num_value_heads") or tc.get("num_attention_heads") or 16)
        n_k_heads = int(tc.get("linear_num_key_heads") or n_v_heads)
        k_dim = int(tc.get("linear_key_head_dim") or tc.get("head_dim") or (hidden // max(1, n_v_heads)) or 128)
        v_dim = int(tc.get("linear_value_head_dim") or k_dim)
        conv_k = int(tc.get("linear_conv_kernel_dim") or tc.get("conv_kernel") or 4)
        conv_dim = 2 * n_k_heads * k_dim + n_v_heads * v_dim
        rec_bytes = n_v_heads * k_dim * v_dim * 4.0
        conv_bytes = conv_dim * conv_k * 2.0
    else:
        expand = int(tc.get("expand") or 2)
        d_inner = int(
            tc.get("mamba_d_inner")
            or tc.get("ssm_d_inner")
            or tc.get("d_inner")
            or (hidden * expand if hidden > 0 else 0)
            or tc.get("intermediate_size")
            or 1024
        )
        d_state = int(tc.get("state_size") or tc.get("ssm_state_size") or tc.get("d_state") or 64)
        conv_k = int(tc.get("conv_kernel") or tc.get("d_conv") or 4)
        rec_bytes = d_inner * d_state * 4.0
        conv_bytes = d_inner * conv_k * 2.0
    return (float(n_lin) * (rec_bytes + conv_bytes)) / float(GIB)


def extract_kv_spec(cfg: dict, st: Any = None) -> dict:
    """Derive a structured KV/state specification from ``config.json`` + optional ``ModelSettings``.

    Supports:
      - Looped SWA+global models (e.g. Inkling-2-Mini: 8 global caches + 40 SWA@1024 caches + ~48-50 MiB/seq state)
      - Hybrid DeltaNet/indexed models (e.g. Qwen3.8-Flash-Next: 30,784 B/tok BF16 + 0.107 GiB/seq state)
      - Replicated-KV MLA models (e.g. GLM-5.3-Flash: ``kv_replicated=True``, 13,056 B/tok + 0.27 GiB/seq state)
      - Standard GQA/MHA dense or MoE HF models (with or without ``sliding_window`` / ``layer_types``)
    """
    tc = st.text_config(cfg) if st is not None else (cfg.get("text_config") or cfg)
    mem = (st.memory if st is not None else {}) or {}

    kv_replicated = bool(mem.get("kv_replicated", False))
    state_gib_per_seq = float(mem.get("state_gib_per_seq", 0.0) or 0.0)
    state_replicated_cfg = mem.get("state_replicated")
    st_runtime_base: float | None = None
    if mem.get("runtime_base_gib") is not None:
        st_runtime_base = round(max(0.0, float(mem["runtime_base_gib"])), 4)
    elif (
        mem.get("card_gib") is not None
        and mem.get("card_after_load_gib") is not None
        and mem.get("load_overhead_gib") is not None
    ):
        st_runtime_base = round(
            max(0.0, float(mem["card_gib"]) - float(mem["card_after_load_gib"])) + float(mem["load_overhead_gib"]),
            4,
        )
    rec_layer_types = tuple(mem.get("recurrent_layer_types") or ())
    extra_rec_lt = frozenset(str(x).lower() for x in rec_layer_types)

    # 1. Explicit kv_caches metadata on ModelSettings (e.g. Inkling-2-Mini)
    if mem.get("kv_caches"):
        out_spec = {
            "kv_caches": mem["kv_caches"],
            "kv_value_bytes": mem.get("kv_value_bytes") or {"bf16": 2.0, "q8": 1.0625, "int8": 1.0625, "fp8": 1.0},
            "kv_replicated": kv_replicated,
            "state_replicated": bool(kv_replicated if state_replicated_cfg is None else state_replicated_cfg),
            "state_gib_per_seq": state_gib_per_seq,
            "applications": mem.get("applications") or [],
            "source": mem.get("kv_note") or mem.get("source") or "model settings kv_caches",
        }
        if st_runtime_base is not None:
            out_spec["runtime_base_gib"] = st_runtime_base
        return out_spec

    # 2. Auto-detect looped / standard SWA + global config (Inkling-2-Mini, Mistral, Qwen2, Phi3)
    loop_cfg = tc.get("loop_config") or {}
    ls = tc.get("loop_layer_index_start", loop_cfg.get("core_start"))
    le = tc.get("loop_layer_index_end", loop_cfg.get("core_end"))
    n_passes = int(tc.get("loop_num_passes", loop_cfg.get("num_passes", 1)) or 1)
    n_layers = int(tc.get("num_hidden_layers") or tc.get("n_layer") or 0)
    layer_types = tc.get("layer_types") or []
    swa_win = tc.get("sliding_window") or tc.get("sliding_window_size") or tc.get("local_attention_window")
    use_swa = tc.get("use_sliding_window", True)

    # Skip generic GQA SWA heuristic for replicated / compressed / shared-KV architectures (e.g. DeepSeek-V4.1 MLA)
    is_compressed_kv = bool(kv_replicated or tc.get("kv_source_layer_ids") or tc.get("kv_lora_rank"))
    if not is_compressed_kv and n_layers > 0 and swa_win and int(swa_win) > 0 and use_swa:
        global_layers: list[int] = []
        local_layers: list[int] = []
        if layer_types and len(layer_types) == n_layers:
            for idx, lt in enumerate(layer_types):
                if "sliding" in str(lt).lower():
                    local_layers.append(idx)
                elif not _is_recurrent_layer_type(lt, extra_rec_lt):
                    global_layers.append(idx)
        elif not layer_types:
            mwl = tc.get("max_window_layers")
            if isinstance(mwl, int) and not isinstance(mwl, bool):
                if 0 < mwl < n_layers:
                    global_layers = list(range(mwl))
                    local_layers = list(range(mwl, n_layers))
                elif mwl <= 0:
                    local_layers = list(range(n_layers))
                # mwl >= n_layers -> all layers are global full attention (local_layers stays empty)
            else:
                local_layers = list(range(n_layers))
        if local_layers:
            n_kv = int(tc.get("num_key_value_heads") or tc.get("num_attention_heads") or 1)
            hd = int(tc.get("head_dim") or (int(tc.get("hidden_size", 0)) // max(1, int(tc.get("num_attention_heads", 1)))))
            swa_kv = int(tc.get("swa_num_key_value_heads") or n_kv)
            swa_hd = int(tc.get("swa_head_dim") or hd)
            apps = [{"layers": [int(ls), int(le) - 1], "count": n_passes}] if (ls is not None and le is not None and n_passes > 1) else []
            caches = []
            if global_layers:
                caches.append({
                    "name": "global",
                    "layers": global_layers,
                    "values_per_token": 2 * n_kv * hd,
                    "window": None,
                })
            caches.append({
                "name": "local",
                "layers": local_layers,
                "values_per_token": 2 * swa_kv * swa_hd,
                "window": int(swa_win),
            })
            if state_gib_per_seq <= 0.0:
                state_gib_per_seq = _estimate_recurrent_state_gib_per_seq(tc, n_layers, layer_types)
            out_spec = {
                "kv_caches": caches,
                "kv_value_bytes": {"bf16": 2.0, "q8": 1.0625, "int8": 1.0625, "fp8": 1.0},
                "kv_replicated": kv_replicated,
                "state_replicated": bool(kv_replicated if state_replicated_cfg is None else state_replicated_cfg),
                "state_gib_per_seq": state_gib_per_seq,
                "applications": apps,
                "source": "derived from config.json global + sliding_window layers",
            }
            if st_runtime_base is not None:
                out_spec["runtime_base_gib"] = st_runtime_base
            return out_spec

    # 3. Settings expression (e.g. Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1, Nanbeige4.3-33B, Llama)
    bf16_bpt: int | None = None
    if st is not None and mem.get("kv_bytes_per_token"):
        try:
            bf16_bpt = int(st.kv_bytes_per_token(tc))
        except Exception as e:
            msg = str(e)
            if "is not allowed" in msg or "function arguments" in msg or "len() argument" in msg:
                raise
            bf16_bpt = None

    # 4. Generic HF config fallback for GQA / MHA / MLA
    if bf16_bpt is None and n_layers > 0:
        if tc.get("kv_lora_rank"):
            # DeepSeek/GLM-style MLA: latent + rope per layer, replicated across TP ranks!
            kv_replicated = True
            latent = int(tc["kv_lora_rank"]) + int(tc.get("qk_rope_head_dim", 0))
            bf16_bpt = n_layers * latent * 2
        else:
            n_att = max(1, int(tc.get("num_attention_heads") or 1))
            n_kv = int(tc.get("num_key_value_heads") or n_att)
            hd = int(tc.get("head_dim") or (int(tc.get("hidden_size", 0)) // n_att))
            full_layers = n_layers
            if layer_types:
                full_layers = sum(
                    1 for lt in layer_types
                    if not _is_recurrent_layer_type(lt, extra_rec_lt)
                )
            bf16_bpt = max(0, full_layers) * 2 * n_kv * hd * 2

    # Generic recurrent+conv state estimation when no explicit state_gib_per_seq is set
    if state_gib_per_seq <= 0.0:
        state_gib_per_seq = _estimate_recurrent_state_gib_per_seq(
            tc, n_layers, layer_types, recurrent_layer_types=rec_layer_types,
        )

    bf16_bpt = int(bf16_bpt or 0)
    # Standard q8/int8 KV ratio: 1.0625/2 of BF16 (or explicit override if settings give one)
    q8_bpt = int(mem.get("kv_bytes_per_token_q8") or round(bf16_bpt * (1.0625 / 2.0)))
    fp8_bpt = int(mem.get("kv_bytes_per_token_fp8") or round(bf16_bpt * 0.5))

    out_spec = {
        "kv_caches": None,
        "kv_bytes_per_token": {"bf16": bf16_bpt, "q8": q8_bpt, "int8": q8_bpt, "fp8": fp8_bpt},
        "kv_replicated": kv_replicated,
        "state_replicated": bool(kv_replicated if state_replicated_cfg is None else state_replicated_cfg),
        "state_gib_per_seq": state_gib_per_seq,
        "applications": [],
        "source": mem.get("source") or "config.json GQA/MLA formula",
    }
    if st_runtime_base is not None:
        out_spec["runtime_base_gib"] = st_runtime_base
    return out_spec


def compute_kv_and_state(
    kv_spec: dict,
    *,
    context_tokens: int,
    users: int = 1,
    kv_dtype: str = "bf16",
    cards: int = 1,
    prompt_rows: int | None = None,
) -> dict:
    """Compute total and per-card KV cache GiB and per-user fixed state GiB.

    ``context_tokens`` is the context length PER USER (total tokens = ``context_tokens * users``).
    For replicated KV (MLA, ``kv_replicated=True``), every card holds the full ``kv_gib_total``.
    For sharded KV (GQA, ``kv_replicated=False``), each card holds ``kv_gib_total / cards``.
    """
    if cards < 1:
        raise ValueError(f"cards must be >= 1, got {cards}")
    if users < 1:
        raise ValueError(f"users must be >= 1, got {users}")
    if context_tokens < 0:
        raise ValueError(f"context_tokens must be >= 0, got {context_tokens}")

    fmt = normalize_kv_dtype(kv_dtype)
    total_tokens = int(context_tokens) * int(users)
    kv_replicated = bool(kv_spec.get("kv_replicated", False))
    caches_rows = None

    if kv_spec.get("kv_caches"):
        kv_gib_total, caches_rows = kv_caches_gib(
            kv_spec, fmt, total_tokens, users, prompt_rows=prompt_rows
        )
    else:
        bpt_map = kv_spec.get("kv_bytes_per_token") or {}
        bpt = bpt_map.get(fmt)
        if bpt is None:
            alt = {"q8": "int8", "int8": "q8"}.get(fmt)
            bpt = bpt_map.get(alt) if alt else None
        if bpt is None and "bf16" in bpt_map and bpt_map["bf16"] is not None:
            bpt = float(bpt_map["bf16"]) * (kv_bytes_per_value(fmt) / 2.0)
        if bpt is None:
            raise ValueError(f"KV spec has no bytes/token for kv_dtype={fmt!r}: {bpt_map}")
        kv_gib_total = (float(bpt) * float(total_tokens)) / float(GIB)

    state_per_seq = float(kv_spec.get("state_gib_per_seq", 0.0) or 0.0)
    state_gib_total = state_per_seq * float(users)
    state_replicated = bool(kv_spec.get("state_replicated", kv_replicated))

    kv_gib_per_card = kv_gib_total if kv_replicated else (kv_gib_total / float(cards))
    state_gib_per_card = state_gib_total if state_replicated else (state_gib_total / float(cards))

    return {
        "kv_dtype": fmt,
        "kv_replicated": kv_replicated,
        "state_replicated": state_replicated,
        "context_tokens": int(context_tokens),
        "users": int(users),
        "total_tokens": total_tokens,
        "cards": int(cards),
        "prompt_rows": prompt_rows,
        "kv_gib_total": kv_gib_total,
        "kv_gib_per_card": kv_gib_per_card,
        "state_gib_total": state_gib_total,
        "state_gib_per_card": state_gib_per_card,
        "kv_caches": caches_rows,
    }


def drafter_footprint_gib(
    drafter: str | float | None,
    *,
    users: int = 1,
    hidden_size: int = 0,
) -> float:
    """Per-card VRAM footprint (GiB) of an optional speculative drafter:
      - 'none' / None -> 0.0
      - 'plain8'      -> default FITQ 1.0 unrotated plain8 drafter (~0.49 GiB for ~2k hidden, ~1.25 GiB for ~4k+ hidden) + 0.039 GiB/user
      - 't6'          -> compact FITQ 1.0 t6 drafter (~0.38 GiB for ~2k hidden, ~0.95 GiB for ~4k+ hidden) + 0.039 GiB/user
      - 'bf16'        -> unquantized BF16 drafter (~1.10 GiB for ~2k hidden, ~2.40 GiB for ~4k+ hidden) + 0.039 GiB/user
      - numeric/size  -> explicit per-card GiB (e.g. '1.2GB', '1.5GiB', '1.2')
    """
    if drafter is None:
        return 0.0
    if isinstance(drafter, (int, float)):
        if float(drafter) < 0:
            raise ValueError(f"drafter GiB must be >= 0, got {drafter}")
        return float(drafter)
    s = str(drafter).strip().lower()
    if s in ("", "none", "off", "0"):
        return 0.0
    large = hidden_size >= 3584
    if s == "plain8":
        base = 1.25 if large else 0.49
        return base + 0.039 * max(1, int(users))
    if s == "t6":
        base = 0.95 if large else 0.38
        return base + 0.039 * max(1, int(users))
    if s == "bf16":
        base = 2.40 if large else 1.10
        return base + 0.039 * max(1, int(users))
    return parse_vram_gib(s)


def estimate_serving_vram(
    *,
    text_weights_bytes: float,
    replicated_text_weights_bytes: float = 0.0,
    vision_bytes: float = 0.0,
    vision_vram_bytes: float | None = None,
    include_vision_vram: bool = False,
    kv_spec: dict,
    context_tokens: int = 4096,
    users: int = 1,
    kv_dtype: str = "bf16",
    cards: int = 1,
    vram_per_card_gib: float | None = None,
    prompt_rows: int | None = None,
    reserve_gib: float = 0.0,
    runtime_base_gib: float | None = None,
    drafter: str | float | None = "none",
    hidden_size: int = 0,
) -> dict:
    """Compute exact estimated serving GPU VRAM (GiB & MiB) per card and total.

    Under multi-GPU TP (``cards > 1``), sharded weights divide by ``cards`` while replicated weights
    (``embed_tokens``, ``norms``, ``routers``, and ``vision`` when ``include_vision_vram=True``) are
    counted 1x per card.
    """
    pr = int(prompt_rows) if prompt_rows is not None else prompt_rows_for_vram(vram_per_card_gib)
    kv = compute_kv_and_state(
        kv_spec,
        context_tokens=context_tokens,
        users=users,
        kv_dtype=kv_dtype,
        cards=cards,
        prompt_rows=pr,
    )
    text_w_gib = float(text_weights_bytes) / float(GIB)
    rep_text_b = max(0.0, min(float(text_weights_bytes), float(replicated_text_weights_bytes)))
    sharded_text_b = max(0.0, float(text_weights_bytes) - rep_text_b)
    eff_vis_vram_b = float(vision_bytes if vision_vram_bytes is None else vision_vram_bytes)
    vis_vram_gib = (eff_vis_vram_b / float(GIB)) if include_vision_vram else 0.0
    sharded_per_card_gib = (sharded_text_b / float(GIB)) / float(cards)
    replicated_per_card_gib = (rep_text_b / float(GIB)) + vis_vram_gib
    weights_per_card_gib = sharded_per_card_gib + replicated_per_card_gib

    dr_per_card_gib = drafter_footprint_gib(drafter, users=users, hidden_size=hidden_size)
    eff_base_gib = resolve_runtime_base_gib(kv_spec, vram_per_card_gib, explicit=runtime_base_gib)
    scratch_gib = runtime_scratch_gib(pr, base_gib=eff_base_gib)

    used_per_card_gib = (
        weights_per_card_gib
        + kv["kv_gib_per_card"]
        + kv["state_gib_per_card"]
        + dr_per_card_gib
        + scratch_gib
    )
    total_with_reserve_per_card_gib = used_per_card_gib + float(reserve_gib)
    return {
        "cards": int(cards),
        "prompt_rows": pr,
        "text_weights_gib": text_w_gib,
        "vision_vram_gib": vis_vram_gib,
        "include_vision_vram": bool(include_vision_vram),
        "weights_total_gib": text_w_gib + vis_vram_gib,
        "sharded_weights_per_card_gib": sharded_per_card_gib,
        "replicated_weights_per_card_gib": replicated_per_card_gib,
        "weights_per_card_gib": weights_per_card_gib,
        "kv_gib_total": kv["kv_gib_total"],
        "kv_gib_per_card": kv["kv_gib_per_card"],
        "kv_replicated": kv["kv_replicated"],
        "state_replicated": kv["state_replicated"],
        "kv_dtype": kv["kv_dtype"],
        "kv_caches": kv["kv_caches"],
        "state_gib_total": kv["state_gib_total"],
        "state_gib_per_card": kv["state_gib_per_card"],
        "drafter_gib_per_card": dr_per_card_gib,
        "runtime_scratch_gib": scratch_gib,
        "reserve_gib": float(reserve_gib),
        "used_per_card_gib": used_per_card_gib,
        "used_per_card_mib": used_per_card_gib * 1024.0,
        "total_per_card_gib": total_with_reserve_per_card_gib,
        "total_all_cards_gib": total_with_reserve_per_card_gib * float(cards),
        "fits": (None if vram_per_card_gib is None else total_with_reserve_per_card_gib <= float(vram_per_card_gib) + 1e-6),
        "headroom_per_card_gib": (
            None if vram_per_card_gib is None else float(vram_per_card_gib) - total_with_reserve_per_card_gib
        ),
    }


def weight_budget_bytes_for_vram(
    *,
    vram_per_card_gib: float,
    cards: int,
    kv_spec: dict,
    context_tokens: int,
    users: int,
    kv_dtype: str = "bf16",
    reserve_gib: float = 2.0,
    drafter: str | float | None = "none",
    hidden_size: int = 0,
    replicated_text_weights_bytes: float = 0.0,
    vision_bytes: float = 0.0,
    vision_vram_bytes: float | None = None,
    include_vision_vram: bool = False,
    prompt_rows: int | None = None,
    runtime_base_gib: float | None = None,
) -> dict:
    """Compute available GPU weight budget (bytes) across ``cards`` cards given hardware-neutral VRAM + KV targets."""
    if vram_per_card_gib <= 0:
        raise ValueError(f"--vram must be > 0, got {vram_per_card_gib}")
    pr = int(prompt_rows) if prompt_rows is not None else prompt_rows_for_vram(vram_per_card_gib)
    kv = compute_kv_and_state(
        kv_spec,
        context_tokens=context_tokens,
        users=users,
        kv_dtype=kv_dtype,
        cards=cards,
        prompt_rows=pr,
    )
    dr_per_card = drafter_footprint_gib(drafter, users=users, hidden_size=hidden_size)
    eff_base_gib = resolve_runtime_base_gib(kv_spec, vram_per_card_gib, explicit=runtime_base_gib)
    scratch = runtime_scratch_gib(pr, base_gib=eff_base_gib)
    # Subtract the exact same non-KV per-card overhead (reserve_gib + full runtime/prompt scratch)
    # that estimate_serving_vram adds so every VRAM-constrained plan fits with headroom >= 0.
    overhead_per_card = float(reserve_gib) + scratch
    per_card_weights_gib = (
        float(vram_per_card_gib)
        - overhead_per_card
        - kv["kv_gib_per_card"]
        - kv["state_gib_per_card"]
        - dr_per_card
    )
    eff_vis_vram_b = float(vision_bytes if vision_vram_bytes is None else vision_vram_bytes)
    vis_vram_gib = (eff_vis_vram_b / float(GIB)) if include_vision_vram else 0.0
    rep_text_gib = max(0.0, float(replicated_text_weights_bytes)) / float(GIB)
    sharded_per_card_budget_gib = per_card_weights_gib - rep_text_gib - vis_vram_gib
    text_weights_budget_gib = sharded_per_card_budget_gib * float(cards) + rep_text_gib
    return {
        "cards": int(cards),
        "vram_per_card_gib": float(vram_per_card_gib),
        "prompt_rows": pr,
        "kv_gib_total": kv["kv_gib_total"],
        "kv_gib_per_card": kv["kv_gib_per_card"],
        "kv_replicated": kv["kv_replicated"],
        "state_replicated": kv["state_replicated"],
        "state_gib_total": kv["state_gib_total"],
        "state_gib_per_card": kv["state_gib_per_card"],
        "drafter_gib_per_card": dr_per_card,
        "overhead_per_card_gib": overhead_per_card,
        "per_card_weights_gib": per_card_weights_gib,
        "replicated_text_gib": rep_text_gib,
        "vision_vram_gib": vis_vram_gib,
        "text_weights_budget_gib": text_weights_budget_gib,
        "text_weights_budget_bytes": text_weights_budget_gib * float(GIB),
        "kv_caches": kv["kv_caches"],
    }


def plan_pp_stages(
    *,
    vram_per_card: list[float] | tuple[float, ...],
    n_layers: int,
    layer_weights_gib: list[float] | tuple[float, ...] | None = None,
    total_layer_weights_gib: float = 0.0,
    embed_gib: float = 0.0,
    vision_vram_gib: float = 0.0,
    lm_head_gib: float = 0.0,
    drafter_gib: float = 0.0,
    kv_spec: dict,
    context_tokens: int = 4096,
    users: int = 1,
    kv_dtype: str = "bf16",
    reserve_gib: float = 2.0,
    prompt_rows: int | None = None,
    runtime_base_gib: float | None = None,
) -> dict:
    """Solve an exact minimax DP for contiguous Pipeline-Parallel (PP) layer partitioning across heterogeneous GPUs.

    Placement model:
      - Stage 0 holds ``embed_tokens`` (+ vision tower when ``vision_vram_gib > 0``).
      - Final stage holds ``lm_head`` (+ speculative drafter when ``drafter_gib > 0``).
      - Model-wide KV cache & per-user fixed state split proportionally by each stage's layer count (never replicated).
      - Runtime scratch + ``reserve_gib`` are budgeted per stage using each card's own ``prompt_rows``.
    """
    cards_v = [float(v) for v in vram_per_card]
    P = len(cards_v)
    L = int(n_layers)
    if P < 1 or any(v <= 0.0 or not math.isfinite(v) for v in cards_v):
        raise ValueError(f"vram_per_card must contain >= 1 positive finite value, got {vram_per_card!r}")
    if L < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if layer_weights_gib is not None:
        if len(layer_weights_gib) != L:
            raise ValueError(f"layer_weights_gib length {len(layer_weights_gib)} != n_layers {L}")
        lw = [max(0.0, float(x)) for x in layer_weights_gib]
    else:
        lw = [max(0.0, float(total_layer_weights_gib)) / float(L)] * L

    # Prefix sums of per-layer weights for O(1) range queries
    pref = [0.0] * (L + 1)
    for idx_l, w_l in enumerate(lw):
        pref[idx_l + 1] = pref[idx_l] + w_l

    # Use conservative prompt_rows across cards for model-wide KV/SWA ring sizing
    pr_kv = int(prompt_rows) if prompt_rows is not None else max(prompt_rows_for_vram(v) for v in cards_v)
    kv_all = compute_kv_and_state(
        kv_spec, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype, cards=1, prompt_rows=pr_kv,
    )
    kv_total_gib = float(kv_all["kv_gib_total"])
    st_total_gib = float(kv_all["state_gib_total"])

    stage_fixed: list[float] = []
    stage_scratch: list[float] = []
    stage_pr: list[int] = []
    stage_ev: list[float] = []
    stage_hd: list[float] = []
    for s in range(P):
        pr_s = int(prompt_rows) if prompt_rows is not None else prompt_rows_for_vram(cards_v[s])
        base_s = resolve_runtime_base_gib(kv_spec, cards_v[s], explicit=runtime_base_gib)
        scr_s = runtime_scratch_gib(pr_s, base_gib=base_s)
        ev_s = (float(embed_gib) + float(vision_vram_gib)) if s == 0 else 0.0
        hd_s = (float(lm_head_gib) + float(drafter_gib)) if s == P - 1 else 0.0
        stage_pr.append(pr_s)
        stage_scratch.append(scr_s)
        stage_ev.append(ev_s)
        stage_hd.append(hd_s)
        stage_fixed.append(float(reserve_gib) + scr_s + ev_s + hd_s)

    min_per_stage = 1 if L >= P else 0
    INF = float("inf")
    # dp[s][k] = (peak_util, sum_sq_util) after assigning first k layers to stages 0..s-1
    dp_cost: list[list[tuple[float, float]]] = [[(INF, INF)] * (L + 1) for _ in range(P + 1)]
    parent: list[list[int]] = [[-1] * (L + 1) for _ in range(P + 1)]
    dp_cost[0][0] = (0.0, 0.0)

    for s in range(P):
        v_s = cards_v[s]
        fx_s = stage_fixed[s]
        rem_stages = P - 1 - s
        max_b = L - rem_stages * min_per_stage
        min_a = s * min_per_stage
        for a in range(min_a, max_b + 1):
            prev_peak, prev_sq = dp_cost[s][a]
            if not math.isfinite(prev_peak):
                continue
            b_lo = a + min_per_stage
            for b in range(b_lo, max_b + 1):
                cnt = b - a
                frac = float(cnt) / float(L)
                tot_s = fx_s + (pref[b] - pref[a]) + (kv_total_gib + st_total_gib) * frac
                util_s = tot_s / v_s
                cand = (max(prev_peak, util_s), prev_sq + util_s * util_s)
                if cand < dp_cost[s + 1][b]:
                    dp_cost[s + 1][b] = cand
                    parent[s + 1][b] = a

    cuts = [0] * (P + 1)
    cuts[P] = L
    cur_k = L
    for s in range(P, 0, -1):
        prev_k = parent[s][cur_k]
        if prev_k < 0:
            raise ValueError(f"unable to partition {L} layers across {P} PP stages")
        cuts[s - 1] = prev_k
        cur_k = prev_k

    stages: list[dict] = []
    partition: list[int] = []
    for s in range(P):
        a, b = cuts[s], cuts[s + 1]
        cnt = b - a
        partition.append(cnt)
        frac = float(cnt) / float(L)
        w_layers = pref[b] - pref[a]
        kv_s = kv_total_gib * frac
        st_s = st_total_gib * frac
        emb_s = float(embed_gib) if s == 0 else 0.0
        vis_s = float(vision_vram_gib) if s == 0 else 0.0
        head_s = float(lm_head_gib) if s == P - 1 else 0.0
        dr_s = float(drafter_gib) if s == P - 1 else 0.0
        weights_s = w_layers + emb_s + vis_s + head_s
        used_s = weights_s + kv_s + st_s + dr_s + stage_scratch[s]
        total_s = used_s + float(reserve_gib)
        headroom_s = cards_v[s] - total_s
        stages.append({
            "stage": s,
            "vram_gib": round(cards_v[s], 4),
            "prompt_rows": stage_pr[s],
            "layers": cnt,
            "layer_range": [a, b - 1] if cnt > 0 else None,
            "layer_weights_gib": round(w_layers, 4),
            "embed_vision_gib": round(emb_s + vis_s, 4),
            "head_drafter_gib": round(head_s + dr_s, 4),
            "weights_gib": round(weights_s, 4),
            "kv_gib": round(kv_s, 4),
            "state_gib": round(st_s, 4),
            "drafter_gib": round(dr_s, 4),
            "runtime_scratch_gib": round(stage_scratch[s], 4),
            "reserve_gib": round(float(reserve_gib), 4),
            "used_gib": round(used_s, 4),
            "total_gib": round(total_s, 4),
            "headroom_gib": round(headroom_s, 4),
            "utilization": round(total_s / cards_v[s], 4),
            "fits": bool(total_s <= cards_v[s] + 1e-6),
        })

    peak_util = max(st["total_gib"] / st["vram_gib"] for st in stages)
    return {
        "parallel": "pp",
        "cards": P,
        "vram_per_card_gib": cards_v,
        "total_vram_gib": round(sum(cards_v), 4),
        "kv_dtype": kv_all["kv_dtype"],
        "kv_gib_total": kv_total_gib,
        "state_gib_total": st_total_gib,
        "pp_layer_partition": partition,
        "vllm_pp_layer_partition": ",".join(str(x) for x in partition),
        "stages": stages,
        "peak_utilization": round(peak_util, 4),
        "min_headroom_gib": round(min(st["headroom_gib"] for st in stages), 4),
        "total_used_gib": round(sum(st["used_gib"] for st in stages), 4),
        "total_all_cards_gib": round(sum(st["total_gib"] for st in stages), 4),
        "fits": all(st["fits"] for st in stages),
    }


def weight_budget_bytes_for_pp_vram(
    *,
    vram_per_card: list[float] | tuple[float, ...],
    n_layers: int,
    kv_spec: dict,
    context_tokens: int,
    users: int,
    kv_dtype: str = "bf16",
    reserve_gib: float = 2.0,
    drafter: str | float | None = "none",
    hidden_size: int = 0,
    embed_bytes: float = 0.0,
    lm_head_bytes: float = 0.0,
    vision_bytes: float = 0.0,
    vision_vram_bytes: float | None = None,
    include_vision_vram: bool = False,
    prompt_rows: int | None = None,
    runtime_base_gib: float | None = None,
) -> dict:
    """Compute maximum total text-weight budget (bytes) fitting heterogeneous PP cards under minimax layer partitioning."""
    cards_v = [float(v) for v in vram_per_card]
    P = len(cards_v)
    if P < 1 or any(v <= 0.0 or not math.isfinite(v) for v in cards_v):
        raise ValueError(f"--vram values must be > 0, got {vram_per_card!r}")
    dr_gib = drafter_footprint_gib(drafter, users=users, hidden_size=hidden_size)
    emb_gib = max(0.0, float(embed_bytes)) / float(GIB)
    head_gib = max(0.0, float(lm_head_bytes)) / float(GIB)
    eff_vis_b = float(vision_bytes if vision_vram_bytes is None else vision_vram_bytes)
    vis_gib = (eff_vis_b / float(GIB)) if include_vision_vram else 0.0

    # Check feasibility at 0 trunk weights first
    zero_pp = plan_pp_stages(
        vram_per_card=cards_v, n_layers=n_layers, total_layer_weights_gib=0.0,
        embed_gib=emb_gib, vision_vram_gib=vis_gib, lm_head_gib=head_gib, drafter_gib=dr_gib,
        kv_spec=kv_spec, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
        reserve_gib=reserve_gib, prompt_rows=prompt_rows, runtime_base_gib=runtime_base_gib,
    )
    if not zero_pp["fits"]:
        max_trunk_gib = 0.0
        best_pp = zero_pp
    else:
        hi = max(0.0, sum(cards_v) - zero_pp["total_all_cards_gib"])
        lo = 0.0
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            cand = plan_pp_stages(
                vram_per_card=cards_v, n_layers=n_layers, total_layer_weights_gib=mid,
                embed_gib=emb_gib, vision_vram_gib=vis_gib, lm_head_gib=head_gib, drafter_gib=dr_gib,
                kv_spec=kv_spec, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
                reserve_gib=reserve_gib, prompt_rows=prompt_rows, runtime_base_gib=runtime_base_gib,
            )
            if cand["fits"]:
                lo = mid
            else:
                hi = mid
        max_trunk_gib = lo
        best_pp = plan_pp_stages(
            vram_per_card=cards_v, n_layers=n_layers, total_layer_weights_gib=max_trunk_gib,
            embed_gib=emb_gib, vision_vram_gib=vis_gib, lm_head_gib=head_gib, drafter_gib=dr_gib,
            kv_spec=kv_spec, context_tokens=context_tokens, users=users, kv_dtype=kv_dtype,
            reserve_gib=reserve_gib, prompt_rows=prompt_rows, runtime_base_gib=runtime_base_gib,
        )

    text_weights_budget_gib = (max_trunk_gib + emb_gib + head_gib) if zero_pp["fits"] else -1.0
    return {
        "parallel": "pp",
        "cards": P,
        "vram_per_card_gib": cards_v,
        "kv_gib_total": best_pp["kv_gib_total"],
        "kv_gib_per_card": best_pp["kv_gib_total"] / float(P),
        "state_gib_total": best_pp["state_gib_total"],
        "state_gib_per_card": best_pp["state_gib_total"] / float(P),
        "drafter_gib_per_card": dr_gib,
        "overhead_per_card_gib": max(st["runtime_scratch_gib"] + st["reserve_gib"] for st in best_pp["stages"]),
        "vision_vram_gib": vis_gib,
        "text_weights_budget_gib": text_weights_budget_gib,
        "text_weights_budget_bytes": text_weights_budget_gib * float(GIB),
        "pp_plan": best_pp,
    }


# ---------------------------------------------------------------------------------------------------- D4: conversion resources
def estimate_conversion_resources(
    *,
    n_layers: int,
    hidden_size: int,
    max_layer_params: int,
    max_linear_dim: int,
    is_moe: bool,
    quality: str = "max",
    calib_rows: int | None = None,
    seq_len: int = 2048,
    calib_bs: int = 8,
    total_params: int = 0,
    n_apps: int | None = None,
    hc_mult: int = 1,
    carry_mult: int | None = None,
    has_history: bool = False,
) -> dict:
    """Upfront estimate of host RAM (GiB), peak GPU VRAM (GiB), and transient scratch disk (GB) for conversion (D4)."""
    eff_calib_rows = int(calib_rows) if calib_rows is not None else (256 if (not is_moe and quality == "max") else 128)
    eff_apps = max(int(n_layers), int(n_apps)) if n_apps is not None else int(n_layers)
    eff_hc = max(1, int(hc_mult))
    base_hidden = max(int(hidden_size), 1024)
    eff_hidden = base_hidden * eff_hc
    is_looped = eff_apps > int(n_layers)
    uses_history = bool(has_history or is_looped)
    eff_carry = (
        max(1, int(carry_mult))
        if carry_mult is not None
        else (max(eff_hc, 9) if uses_history else eff_hc)
    )
    carry_width = base_hidden * eff_carry

    # One decoder layer loaded in BF16 (2 B/param) + autograd/quantizer working buffers
    layer_bf16_gib = (max_layer_params * 2.0) / float(GIB)
    # Dense Hessian H_in / H_out matrices in FP64/FP32 for the largest linear projection
    hess_gib = (max_linear_dim * max_linear_dim * 8.0 * 3.0) / float(GIB)
    # Calibration batch activation peak
    act_gib = (calib_bs * seq_len * eff_hidden * 16.0 * 2.0) / float(GIB)
    # CUDA context + trellis search beam buffers (~1.5 GiB)
    cuda_base_gib = 1.5
    # Two-sided H_out backward needs ~1.8x layer weights for activations + gradients
    twosided = quality in ("standard", "max")
    vram_layer_mult = 2.2 if twosided else 1.4
    peak_gpu_vram_gib = cuda_base_gib + layer_bf16_gib * vram_layer_mult + hess_gib + act_gib

    # Host RAM: layer staging + pinned buffers + hidden-state row chunk + Python/torch overhead
    # (Looped auto_sensitivity spills clean history >2 GiB to disk, keeping per-shard host RAM bounded!)
    hidden_stream_gib = (eff_calib_rows * seq_len * carry_width * 2.0) / float(GIB)
    loop_sens_extra = 2.0 if (is_looped and quality == "max") else 0.0
    host_ram_gib = 3.0 + layer_bf16_gib * 2.0 + min(hidden_stream_gib * 2.0, 16.0) + (2.0 if is_moe else 0.5) + loop_sens_extra

    # Transient disk: hidden state streams (2x parity for convert + hout boundary/gradient files if twosided).
    # History-carried hout (looped or unlooped AttnRes) stores compact history files of width D plus 2 carried
    # gradient files of width W = D * carry_mult.
    if twosided:
        if uses_history:
            hout_disk_gb = ((eff_apps * base_hidden + 2 * carry_width + base_hidden) * eff_calib_rows * seq_len * 2.0 * 1.25) / float(GB)
        else:
            hout_disk_gb = ((eff_apps + 3) * eff_calib_rows * seq_len * eff_hidden * 2.0 * 1.25) / float(GB)
    else:
        hout_disk_gb = 0.0
    conv_stream_gb = (2.0 * eff_calib_rows * seq_len * carry_width * 2.0) / float(GB)
    # Live-P1: Looped convert saves early-pass per-application activation/capture files under work/loop/
    # (sum(max(0, p - 1)) == eff_apps - n_layers early passes * rows * seq_len * D * 2 B).
    loop_early_gb = (
        (max(0, eff_apps - int(n_layers)) * eff_calib_rows * seq_len * base_hidden * 2.0) / float(GB)
        if is_looped
        else 0.0
    )
    work_records_gb = (total_params * 0.65) / float(GB) if total_params > 0 else 0.0
    scratch_disk_gb = max(1.0, hout_disk_gb + conv_stream_gb + loop_early_gb + work_records_gb)

    return {
        "estimated_host_ram_gib": round(host_ram_gib, 1),
        "estimated_gpu_vram_gib": round(peak_gpu_vram_gib, 1),
        "estimated_scratch_disk_gb": round(scratch_disk_gb, 1),
        "recommended_row_chunk": "off" if is_looped else "auto",
        "recommended_segment": "1" if (uses_history or peak_gpu_vram_gib >= 16.0) else "auto",
        "basis": "calculated",
    }


def estimate_hout_segment_terms(arch, *, blk: int = 16, experts: str = "off") -> tuple[int, int, int]:
    """Return ``(layer_bytes, hout_acc_bytes, max_gram_dim)`` for the heaviest layer in ``arch``."""
    import torch

    item = torch.empty((), dtype=arch.dtype).element_size()
    st_obj = getattr(arch, "st", None)
    skip = tuple(getattr(arch, "no_grad_linears", ()))
    is_moe = bool(getattr(arch, "moe", False))
    layer_bytes = hout_acc_bytes = max_gram_dim = 0
    if hasattr(arch, "ck") and hasattr(arch, "layer_names"):
        try:
            for l in range(int(arch.n_layers)):
                lb = acc_b = max_g = 0
                lp = arch.layer_prefix(l) if hasattr(arch, "layer_prefix") else ""
                for k in arch.layer_names(l):
                    if st_obj is not None and hasattr(st_obj, "host_side") and st_obj.host_side(k):
                        continue
                    info = arch.ck.info(k)
                    sh, offs = info.get("shape"), info.get("data_offsets")
                    lb += (int(math.prod(int(x) for x in sh)) * item if sh else
                           max(0, int(offs[1]) - int(offs[0])) if isinstance(offs, (list, tuple)) and len(offs) == 2 else 0)
                    if not (sh and len(sh) == 2 and k.endswith(".weight")):
                        continue
                    rel = k[len(lp):] if (lp and k.startswith(lp)) else k
                    mod = rel[: -len(".weight")]
                    if any(mod == s or mod.endswith("." + s) for s in skip):
                        continue
                    is_routed = False
                    if st_obj is not None and hasattr(st_obj, "classify"):
                        try:
                            role, kind = st_obj.classify(k)
                            is_routed = (role in ("experts", "expert") or kind == "expert")
                        except Exception:
                            is_routed = is_moe and ".experts." in rel
                    elif is_moe and ".experts." in rel:
                        is_routed = True
                    if is_routed:
                        continue
                    out_dim = int(sh[0])
                    if out_dim > 0:
                        acc_b += out_dim * out_dim * 4
                        max_g = max(max_g, out_dim)
                if experts != "off" and is_moe:
                    tc = getattr(arch, "tc", None)
                    n_e = int(getattr(tc, "num_experts", 0) or getattr(tc, "n_routed_experts", 0) or 0) if tc is not None else 0
                    i_e = int(getattr(tc, "moe_intermediate_size", 0) or getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
                    d_e = int(getattr(arch, "D", 0) or 0)
                    if n_e > 0 and i_e > 0 and d_e > 0:
                        acc_b += n_e * (2 * i_e + d_e) * int(blk) * 4
                layer_bytes = max(layer_bytes, lb)
                hout_acc_bytes = max(hout_acc_bytes, acc_b)
                max_gram_dim = max(max_gram_dim, max_g)
        except Exception:
            layer_bytes = hout_acc_bytes = max_gram_dim = 0
    tc = getattr(arch, "tc", None)
    d_h = max(1, int(getattr(arch, "D", 0) or (getattr(tc, "hidden_size", 0) if tc is not None else 0) or 1))
    d_ff = int(getattr(tc, "intermediate_size", 0) or 0) if tc is not None else 0
    d_sh = int(getattr(tc, "shared_expert_intermediate_size", 0) or 0) if tc is not None else 0
    if layer_bytes <= 0:
        layer_bytes = (4 * d_h * d_h + 3 * d_h * d_ff) * item if (not is_moe and d_ff > 0) else max(1, d_h * d_h * 12 * item)
    if hout_acc_bytes <= 0:
        if not is_moe and d_ff > 0:
            hout_acc_bytes = (2 * d_ff * d_ff + 4 * d_h * d_h) * 4
            max_gram_dim = max(max_gram_dim, d_ff, d_h)
        else:
            hout_acc_bytes = (4 * d_h * d_h + 2 * d_sh * d_sh) * 4
            max_gram_dim = max(max_gram_dim, d_h, d_sh)
    return layer_bytes, hout_acc_bytes, max_gram_dim


def hout_offload_vram_headroom_bytes(*, hout_acc_bytes: int = 0, max_gram_dim: int = 0) -> int:
    """VRAM headroom ``hout`` backward needs beyond layer weights: base allocator/autograd
    headroom + resident FP32 H_out accumulators + ``2 * g_dim^2 * 4`` Gram workspace.
    That ``2 * g_dim^2 * 4`` term equals ``g_dim^2 * 8``, covering the FP32 Gram PSD
    check and a single tripped FP64 fallback accumulator during ``_run_bwd_pass(fb_caps)``
    (``lay.clear(); free()`` releases unreferenced layer weights before GPU ``is_gram_psd``
    checks each FP64 Gram without allocating an extra FP32 copy up front)."""
    from fitq.convert.families._common import DEFAULT_OFFLOAD_HEADROOM_BYTES

    g = max(0, int(max_gram_dim))
    return int(DEFAULT_OFFLOAD_HEADROOM_BYTES) + max(0, int(hout_acc_bytes)) + (2 * g * g * 4)


def estimate_hout_segment_from_vram(
    n_layers: int,
    free_vram_bytes: int,
    layer_bytes: int,
    *,
    hout_acc_bytes: int = 0,
    max_gram_dim: int = 0,
) -> int:
    """Single source of truth for ``hout --segment auto`` sizing from free VRAM, weights, H_out accumulators, and Gram PSD scratch."""
    n_l = max(1, int(n_layers))
    free_b = int(free_vram_bytes)
    if free_b <= 0:
        return 1
    lb = max(1, int(layer_bytes))
    acc_b = max(0, int(hout_acc_bytes))
    g_dim = max(0, int(max_gram_dim))
    if acc_b == 0 and g_dim == 0:
        per_layer_est = max(1, int(lb * 2.5))
        usable = int(free_b * 0.70)
        return max(1, min(n_l, usable // per_layer_est))
    # Per-layer resident VRAM during segment backward:
    # - model-dtype weights (~1.25x staging/autograd margin) + FP32 dense H_out accumulators (~1.10x allocator margin)
    # - floored at 2.5x layer_bytes so weight-heavy MoE models retain conservative weight/activation headroom
    per_layer_est = max(1, int(lb * 2.5), int(lb * 1.25) + int(acc_b * 1.10))
    # One-time peak transient scratch for the largest linear's syrk_gram -> is_gram_psd -> FP64 fallback (~3x FP64 Gram)
    peak_scratch = 3 * g_dim * g_dim * 8
    # Reserve >= 15% free VRAM headroom for CUDA context, autograd window, and allocator fragmentation
    usable = int(free_b * 0.85) - peak_scratch
    if usable <= 0:
        return 1
    return max(1, min(n_l, usable // per_layer_est))


def estimate_hout_segment(
    *,
    n_layers: int,
    hidden_size: int,
    total_params: int = 0,
    is_looped: bool = False,
    has_history: bool = False,
    is_moe: bool = False,
    hout_acc_bytes: int = 0,
    max_gram_dim: int = 0,
    gpus: list[str] | None = None,
    stage_device: str = "auto",
    free_vram_bytes_override: int | None = None,
    query_gpus_fn=None,
) -> int:
    """Estimate the segment length ``hout --segment auto`` selects without initializing CUDA in the parent process."""
    n_l = max(1, int(n_layers))
    if is_looped or has_history:
        return 1
    free_vram = free_vram_bytes_override
    if free_vram is None:
        want_cuda = bool(gpus) or str(stage_device).startswith("cuda") or str(stage_device) == "auto"
        if want_cuda:
            if query_gpus_fn is None:
                from fitq.convert.runtime.subprocess_orch import query_nvidia_smi_gpus as query_gpus_fn
            smi = query_gpus_fn()
            if smi:
                sel: list[str] = [str(g) for g in (gpus or ()) if str(g) in smi]
                if not sel:
                    from fitq.convert.runtime.subprocess_orch import visible_devices_var
                    cvd = os.environ.get(visible_devices_var())
                    if cvd is not None:
                        sel = [t.strip() for t in cvd.split(",") if t.strip() in smi]
                if not sel:
                    first = sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)[0]
                    sel = [first]
                free_vram = min(smi[gid][0] for gid in sel)
    if free_vram is None or free_vram <= 0:
        return 1
    d_i = max(1, int(hidden_size))
    if total_params > 0:
        layer_bytes = max(1, (int(total_params) * 2) // n_l)
    else:
        layer_bytes = max(1, d_i * d_i * 12 * 2)
    acc_b = max(0, int(hout_acc_bytes))
    g_dim = max(0, int(max_gram_dim))
    if acc_b == 0 and g_dim > 0:
        if not is_moe:
            acc_b = (2 * g_dim * g_dim + 4 * d_i * d_i) * 4
        else:
            acc_b = (4 * d_i * d_i) * 4
    return estimate_hout_segment_from_vram(
        n_l, int(free_vram), layer_bytes, hout_acc_bytes=acc_b, max_gram_dim=g_dim,
    )


def hout_scratch_per_row_bytes(
    *,
    n_apps: int,
    seq_len: int,
    hidden_size: int,
    hc_mult: int = 1,
    is_looped: bool = False,
    has_history: bool = False,
    carry_mult: int | None = None,
    segment: int = 1,
    safety_margin: float = 1.25,
    itemsize: int = 2,
) -> int:
    """Transient disk scratch bytes per row for ``hout`` (shared across ``quantize``, ``memory``, and ``hout``)."""
    d_i = max(1, int(hidden_size))
    s_i = max(1, int(seq_len))
    a_i = max(1, int(n_apps))
    it = max(1, int(itemsize))
    if is_looped or has_history:
        cm = max(1, int(carry_mult)) if carry_mult is not None else max(int(hc_mult), 9)
        w_i = d_i * cm
        raw = (a_i * d_i + 2 * w_i + d_i) * s_i * it
    else:
        seg = max(1, int(segment))
        eff_hidden = d_i * max(1, int(hc_mult))
        n_files = math.ceil(a_i / seg) + 3
        raw = n_files * s_i * eff_hidden * it
    if safety_margin != 1.0:
        return max(1, int(math.ceil(raw * float(safety_margin))))
    return max(1, int(raw))


def select_hout_row_chunk(
    work_dir: Path,
    *,
    n_layers: int,
    hidden_size: int,
    n_rows: int,
    seq_len: int,
    is_looped: bool,
    has_history: bool = False,
    hc_mult: int = 1,
    carry_mult: int | None = None,
    n_apps: int | None = None,
    segment: int = 1,
    free_disk_fn=None,
) -> str:
    """Prefer ``--row-chunk off`` (enabling ``--segment auto``) when disk space suffices for one-pass H_out work files."""
    if is_looped:
        return "off"
    eff_apps = max(int(n_layers), int(n_apps)) if n_apps is not None else int(n_layers)
    per_row = hout_scratch_per_row_bytes(
        n_apps=eff_apps,
        seq_len=seq_len,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        is_looped=False,
        has_history=has_history,
        carry_mult=carry_mult,
        segment=segment,
        safety_margin=1.0,
    )
    est_bytes = max(1, per_row * int(n_rows))
    if free_disk_fn is None:
        from fitq.convert.runtime.subprocess_orch import free_disk_bytes as free_disk_fn
    free_bytes = free_disk_fn(work_dir)
    if free_bytes is None:
        return "off"
    return "off" if free_bytes >= 2 * est_bytes else "auto"


def estimate_sens_clean_cache_bytes(
    model_dir: Path | str,
    *,
    max_rows: int = 32,
    max_tokens: int = 1024,
) -> int | None:
    """Estimate FP32 byte size of ``auto_sensitivity`` shared ``clean_cache`` from ``config.json`` (no CUDA/weights)."""
    import json

    cfg_p = Path(model_dir) / "config.json"
    if not cfg_p.is_file():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = next(
        (cfg[k] for k in ("text_config", "llm_config", "language_config") if isinstance(cfg.get(k), dict)),
        cfg,
    )
    hidden = tc.get("hidden_size") or cfg.get("hidden_size")
    n_layers = tc.get("num_hidden_layers") or cfg.get("num_hidden_layers")
    if not (isinstance(hidden, int) and hidden > 0 and isinstance(n_layers, int) and n_layers > 0):
        return None
    from fitq.convert.settings import compute_carry_spec, for_config

    try:
        st_cfg = for_config(cfg)
    except Exception:
        st_cfg = None
    spec = compute_carry_spec(cfg, st_cfg, int(n_layers))
    n_apps = int(spec.n_apps) if int(spec.n_apps) > int(n_layers) else int(n_layers)
    if n_apps == int(n_layers):
        # Also honor generic / synthetic loop keys (loop_count, loop_repeat, loop_start, loop_end).
        lc = tc.get("loop_config") if isinstance(tc.get("loop_config"), dict) else (
            cfg.get("loop_config") if isinstance(cfg.get("loop_config"), dict) else {}
        )
        loop_count = next(
            (v for d in (tc, lc, cfg) for k in ("loop_count", "loop_repeat", "loop_num_passes", "num_passes")
             if isinstance((v := d.get(k)), int) and not isinstance(v, bool) and v > 1),
            1,
        )
        loop_start = next(
            (v for d in (tc, lc, cfg) for k in ("loop_layer_index_start", "core_start", "loop_start")
             if isinstance((v := d.get(k)), int) and not isinstance(v, bool)),
            None,
        )
        loop_end = next(
            (v for d in (tc, lc, cfg) for k in ("loop_layer_index_end", "core_end", "loop_end")
             if isinstance((v := d.get(k)), int) and not isinstance(v, bool)),
            None,
        )
        if loop_count > 1:
            if loop_start is not None and loop_end is not None and loop_end > loop_start:
                n_apps = int(n_layers) + (loop_count - 1) * (loop_end - loop_start)
            else:
                n_apps = int(n_layers) * loop_count
    hc_mult = max(1, int(spec.hc_mult))
    if hc_mult == 1:
        for hk in ("hc_count", "hc_mult", "hyper_connection_expansion_rate", "mhc_n"):
            v = tc.get(hk) if tc.get(hk) is not None else cfg.get(hk)
            if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
                hc_mult = int(v)
                break
    # h000 .. h{n_apps} (width D * hc_mult for non-looped, D for looped/history) + h_final_norm (width D) in FP32 (4 B/elem).
    eff_width = int(hidden) * (1 if n_apps > int(n_layers) else hc_mult)
    rows_toks_4 = max(1, int(max_rows)) * max(1, int(max_tokens)) * 4
    return (int(n_apps + 1) * eff_width + int(hidden)) * rows_toks_4

