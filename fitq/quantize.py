# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""High-level FITQ quantization orchestrator (``fitq quantize``).

Runs the unified FITQ pipeline end-to-end with clean hardware-neutral targeting and
optional multi-GPU orchestration (``--gpus 0,1,...`` / ``--gpus auto``):
  1. ``ingest``      — tokenize & pack plain ``.jsonl`` / ``.txt`` / dir / ``cat=file.jsonl`` / HF dataset (skipped if ``--text`` is already packed)
  2. ``sensitivity`` — fast 32-row stratified multi-domain KL + auto-scaled clean MoE routing pass (default ``--quality max`` without precomputed ``--sensitivity``; sharded across ``--gpus``)
  3. ``plan_map``    — unified DP + per-expert MoE width-map synthesis (when ``sensitivity`` runs)
  4. ``hout``        — compute output-side Fisher statistics in a clean subprocess with ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (``--experts off``; sharded via ``--row-range`` across ``--gpus``)
  5. ``convert``     — quantize the checkpoint into a FITQ model folder (``model.fitq`` + tokenizer/configs; MoE lead+workers across ``--gpus``)
  6. ``verify``      — verify header, payload SHA-256s, ``model.fitq.sha256``, FITQ codes, finite non-zero scales, TP compatibility, and folder files; cleans up ``work_dir`` ONLY after verified PASS

Sizing modes (give at most one):
  - ``--vram SIZE [--cards N] [--context TOK] [--users U] [--kv-dtype bf16|q8] [--reserve SIZE] [--drafter ...]``
  - ``--target-gb G`` (on-disk GB cap)
  - ``--bpw B`` (average trunk bits/weight)
  - ``--bits {2,2.5,3,3.5,4,5,6}`` (uniform FITQ trellis width)
  - ``--width-map FILE`` (explicit ``qf-widthmap/1`` map)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from enum import Enum
import errno
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fitq.budget import automap, rules
from fitq.budget.memory import (
    estimate_hout_segment as _estimate_hout_segment,
    hout_scratch_per_row_bytes as _hout_scratch_per_row_bytes,
    linear_attention_dependency_warning as _linear_attention_dependency_warning,
    select_hout_row_chunk as _select_hout_row_chunk,
)
from fitq.budget.solver import (
    build_automap_kwargs,
    enforce_lowbit_gate,
    enforce_prefer_speed_moe,
    validate_targeting_opts,
)
from fitq.convert.runtime.atomic import atomic_write_json
from fitq.convert.runtime.subprocess_orch import (
    MergeMode,
    compute_row_ranges,
    detect_visible_gpus as _detect_visible_gpus,
    free_disk_bytes as _free_disk_bytes,
    gpu_env as _gpu_env,
    has_valid_hout_manifest as _has_valid_hout_manifest,
    is_safe_work_dir as _is_safe_work_dir_to_delete,
    parse_gpus as _orch_parse_gpus,
    query_nvidia_smi_gpus as _query_nvidia_smi_gpus,
    run_parallel_shard_merge as _orch_run_parallel_shard_merge,
    run_stage as _run_stage_subprocess,
    spawn_stage as _spawn_stage_subprocess,
    subprocess_env as _subprocess_env,
    terminate_procs as _terminate_procs,
    visible_devices_var as _visible_devices_var,
)
from fitq.format.codes import ASYM_MAX_EFFORT, LOWBIT_GATE_WEIGHTS, default_code, effort_ok, parse_bits
from fitq.plan import PlanError, add_targeting_arguments, parse_targeting_options, resolve_model_dir
from fitq.text import ingest as text_ingest
from fitq.text.schema import peek_calib_meta as _peek_prebuilt_calib_meta

DEFAULT_CALIB_TEXT = text_ingest.FALLBACK_HF_CALIB
DEFAULT_DENSE_CALIB_ROWS = 128
DEFAULT_DENSE_MAX_CALIB_ROWS = 256
DEFAULT_MOE_BASE_CALIB_ROWS = 128
MAX_AUTO_MOE_COVERAGE_ROWS = 2048


DEFAULT_PACK_MODE = "single-doc"


def _resolve_default_calib() -> tuple[str, bool]:
    """Return ``(spec, is_bundled)`` for default calibration text."""
    return text_ingest.default_calib_source()


def _auto_moe_coverage_rows(model_dir: Path, seq_len: int, base_rows: int) -> int:
    """Auto-size extra MoE coverage pool rows from the model's ``(E, top_k, d_in)`` in ``config.json``."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return base_rows
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return base_rows
    cfgs = [raw]
    for sub in ("text_config", "llm_config", "language_config"):
        if isinstance(raw.get(sub), dict):
            cfgs.insert(0, raw[sub])

    def _pick(keys: tuple[str, ...]) -> int | None:
        for c in cfgs:
            for k in keys:
                v = c.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    return int(v)
        return None

    n_exp = _pick(("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"))
    if n_exp is None or n_exp <= 1:
        return base_rows
    top_k = _pick(("num_experts_per_tok", "num_selected_experts", "top_k", "router_top_k")) or 2
    d_in = _pick(("hidden_size", "d_model", "n_embd")) or 2048
    cover_n = 2 * d_in
    # 4x skew factor over uniform routing so cold-tail experts reach N >= 2 * d_in; per-layer capture stops early once full
    need = int(math.ceil(4.0 * float(n_exp) * float(cover_n) / float(max(1, top_k * int(seq_len)))))
    return min(MAX_AUTO_MOE_COVERAGE_ROWS, max(int(base_rows), need))

PIPELINE_STATE_FORMAT = "fitq-pipeline-state/1"

_VISION_TO_DRIVER = {"omit": "omit", "int8": "int8row", "exact": "exact"}
_MTP_TO_DRIVER = {"omit": "omit", "keep": "packed4"}
_PKG_ROOT = Path(__file__).resolve().parents[1]


class StageState(str, Enum):
    """Explicit execution state of a ``fitq quantize`` pipeline stage."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"


class QuantizeError(ValueError):
    """Hard refusal for invalid ``fitq quantize`` inputs or configuration."""


def parse_gpus(spec: str | None) -> list[str]:
    """Parse ``--gpus`` spec (``0,1,2,3`` or ``auto``) into a deduplicated list of physical/visible GPU IDs."""
    return _orch_parse_gpus(spec, error_cls=QuantizeError)


_CONVERT_SIGNATURE_STRIP_FLAGS = frozenset({
    "--low-disk",
    "--keep-work",
    "--defer-work-cleanup",
    "--allow-converter-upgrade",
})


def _strip_argv_flags(
    argv: list[str],
    val_flags: tuple[str, ...] = (),
    bool_flags: frozenset[str] | tuple[str, ...] = (),
) -> list[str]:
    norm: list[str] = []
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok in val_flags:
            i += 2
            continue
        if tok in bool_flags:
            i += 1
            continue
        norm.append(tok)
        i += 1
    return norm


def _normalize_stage_for_signature(stage: dict) -> dict:
    """Strip ephemeral execution knobs (--row-chunk, --mem-divisor, hout --segment, --offload-experts*, --expert-source, --stream-wave-size, --clean-shard, --pipeline, disk/cleanup flags) from plan_signature."""
    ephemeral_offload = ("--offload-experts", "--offload-expert-chunk", "--expert-source")
    ephemeral_sens = (*ephemeral_offload, "--stream-wave-size", "--clean-shard")
    name = stage.get("name")
    if name == "hout":
        return {
            "name": "hout",
            "module": stage.get("module"),
            "argv": _strip_argv_flags(list(stage.get("argv") or ()), ("--row-chunk", "--mem-divisor", "--segment", *ephemeral_offload)),
        }
    val_strip = (
        (*ephemeral_offload, "--pipeline")
        if name == "convert"
        else (ephemeral_sens if name == "sensitivity" else ephemeral_offload)
    )
    bool_strip = _CONVERT_SIGNATURE_STRIP_FLAGS if name == "convert" else ()
    out = {
        "name": name,
        "module": stage.get("module"),
        "argv": _strip_argv_flags(list(stage.get("argv") or ()), val_strip, bool_strip),
    }
    if "multi_gpu" in stage:
        mg = dict(stage["multi_gpu"])
        mg.pop("clean_shard", None)
        if isinstance(mg.get("lead"), dict) and "argv" in mg["lead"]:
            mg["lead"] = {**mg["lead"], "argv": _strip_argv_flags(list(mg["lead"]["argv"]), val_strip, bool_strip)}
        if isinstance(mg.get("workers"), list):
            mg["workers"] = [
                {**w, "argv": _strip_argv_flags(list(w["argv"]), val_strip, bool_strip)}
                if isinstance(w, dict) and "argv" in w else w
                for w in mg["workers"]
            ]
        if isinstance(mg.get("clean_argv"), list):
            mg["clean_argv"] = _strip_argv_flags(list(mg["clean_argv"]), val_strip, bool_strip)
        if isinstance(mg.get("shards"), list):
            mg["shards"] = [
                {**sh, "argv": _strip_argv_flags(list(sh["argv"]), val_strip, bool_strip)}
                if isinstance(sh, dict) and "argv" in sh else sh
                for sh in mg["shards"]
            ]
        out["multi_gpu"] = mg
    return out


def plan_signature(plan: dict) -> str:
    """Deterministic SHA-256 signature of a normalized ``fitq quantize`` plan for safe resume."""
    payload = {
        "model": str(Path(plan["model"]).resolve()),
        "model_settings": plan.get("model_settings"),
        "quality": plan.get("quality"),
        "prefer_speed": plan.get("prefer_speed"),
        "vision": plan.get("vision"),
        "mtp": plan.get("mtp"),
        **({"embedding": plan.get("embedding")} if plan.get("embedding", "int8row") != "int8row" else {}),
        **({"table": plan.get("table")} if plan.get("table", rules.TABLE_DEFAULT) != rules.TABLE_DEFAULT else {}),
        **({"role_widths": plan.get("role_widths")} if plan.get("role_widths") else {}),
        "tp_safe": plan.get("tp_safe"),
        "gpus": plan.get("gpus") or [],
        "sizing": plan.get("sizing"),
        "fitq_format": plan.get("fitq_format"),
        "out": str(Path(plan["out"]).resolve()),
        "stages": [_normalize_stage_for_signature(s) for s in plan.get("stages", [])],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _write_pipeline_state(path: Path, state: dict) -> None:
    atomic_write_json(path, state, indent=2, sort_keys=True, trailing_newline=True)


def _init_or_resume_state(plan: dict) -> tuple[Path, dict]:
    """Load and verify existing ``pipeline_state.json`` for resume, or initialize a new one atomically."""
    state_path = Path(plan["work"]) / "pipeline_state.json"
    sig = plan_signature(plan)
    if state_path.is_file():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise QuantizeError(f"cannot read {state_path}: {e}") from None
        if not isinstance(prev, dict) or prev.get("format") != PIPELINE_STATE_FORMAT:
            raise QuantizeError(f"{state_path}: invalid pipeline state format (expected {PIPELINE_STATE_FORMAT!r})")
        if prev.get("signature") != sig:
            raise QuantizeError(
                f"cannot resume from {state_path}: config signature mismatch "
                f"(existing {str(prev.get('signature'))[:12]} != current {sig[:12]}); "
                f"use a fresh --work directory or match the original options"
            )
        return state_path, prev
    state = {
        "format": PIPELINE_STATE_FORMAT,
        "signature": sig,
        "stages": {s["name"]: {"state": StageState.PENDING.value, "rc": None} for s in plan["stages"]},
    }
    _write_pipeline_state(state_path, state)
    return state_path, state


def _validate_text_inputs(text_specs: list[str] | None, domain_weights: str | None) -> tuple[list[tuple[str | None, str]], bool, bool, bool]:
    """Validate ``--text`` specs and return ``(parsed_specs, is_prebuilt_dir, used_default, used_bundled_default)``."""
    used_default = not text_specs
    used_bundled = False
    if used_default:
        def_spec, used_bundled = _resolve_default_calib()
        eff_specs = [def_spec]
    else:
        eff_specs = text_specs
    try:
        parsed = text_ingest.parse_text_specs(eff_specs)
        if domain_weights is not None:
            text_ingest.parse_domain_weights(domain_weights)
    except text_ingest.IngestError as e:
        raise QuantizeError(str(e)) from None

    if len(parsed) == 1 and parsed[0][0] is None and text_ingest.is_prebuilt_calib_dir(parsed[0][1]):
        return parsed, True, False, False

    if not used_bundled and len(parsed) == 1 and parsed[0][0] is None:
        try:
            if (
                text_ingest.DEFAULT_CALIB_PATH.is_file()
                and Path(parsed[0][1]).resolve() == text_ingest.DEFAULT_CALIB_PATH.resolve()
            ):
                used_bundled = True
        except OSError:
            pass

    # Validate local paths exist (never mistake missing local .jsonl/.txt paths for HuggingFace datasets!)
    for _cat, src in parsed:
        p = Path(src)
        if not p.exists() and not text_ingest.is_hf_dataset_spec(src):
            raise QuantizeError(f"--text {src}: file or directory not found")
    return parsed, False, used_default, used_bundled


def _peek_prebuilt_calib_rows(text_dir: Path) -> tuple[int | None, int | None]:
    """Return ``(rows, base_rows)`` from a prebuilt calibration directory's ``manifest.json`` (or ``tokens.pt``)."""
    rows, base_rows, _ = _peek_prebuilt_calib_meta(text_dir)
    return rows, base_rows


def _preflight_checks(plan: dict, a: argparse.Namespace) -> None:
    """Fast upfront checks before multi-hour sensitivity/H_out stages (zero CUDA init in parent)."""
    from fitq.format import header as hx_header

    model_dir = Path(plan["model"])
    try:
        hx_header.source_files_meta(model_dir)
    except hx_header.HxFormatError as e:
        raise QuantizeError(f"preflight failed: {e}") from None

    stage_dev = str(getattr(a, "device", "cuda") or "cuda").strip().lower()
    needs_cuda = (bool(plan.get("gpus")) or stage_dev != "cpu") and any(
        s["name"] in ("convert", "hout", "sensitivity") for s in (plan.get("stages") or [])
    )
    if not needs_cuda:
        return

    gpus = [str(g) for g in (plan.get("gpus") or [])]
    if not gpus:
        cvd = os.environ.get(_visible_devices_var())
        if cvd is not None:
            gpus = [t.strip() for t in cvd.split(",") if t.strip()]
    smi = _query_nvidia_smi_gpus()
    if smi:
        selected = [g for g in gpus if g in smi] if gpus else sorted(smi.keys(), key=lambda x: int(x) if x.isdigit() else 0)
        for gid in selected:
            _, (maj, minr) = smi[gid]
            if maj < 8:
                raise QuantizeError(
                    f"preflight failed: GPU {gid} has compute capability sm_{maj}{minr}; "
                    f"FITQ CUDA trellis encoders require NVIDIA Ampere or newer (sm_80+)"
                )

    from fitq.convert.runtime import build as cuda_build
    ch = cuda_build.cuda_home()
    if cuda_build.is_hip():
        hipcc = (Path(ch) / "bin" / "hipcc") if ch else None
        if not (hipcc and hipcc.is_file()) and shutil.which("hipcc") is None:
            raise QuantizeError(
                "preflight failed: ROCm compiler 'hipcc' not found (install ROCm or set ROCM_HOME)"
            )
    else:
        nvcc = (Path(ch) / "bin" / "nvcc") if ch else None
        if not (nvcc and nvcc.is_file()) and shutil.which("nvcc") is None:
            raise QuantizeError(
                "preflight failed: CUDA compiler 'nvcc' not found (install the CUDA toolkit or set CUDA_HOME "
                "so FITQ CUDA trellis extensions can compile)"
            )


def _hout_cmd(
    model_dir: Path, text_dir: Path, out_dir: Path, device: str, threads: int,
    hout_row_chunk: str, hout_rows: int | None, model_settings: str | None,
    offload_argv: list[str] | None = None, extra: list[str] | None = None,
    width_map: str | None = None, segment: str | None = None,
) -> list[str]:
    argv = [
        "--model", str(model_dir), "--text", str(text_dir), "--out", str(out_dir),
        "--device", device, "--threads", str(threads),
        "--experts", "off", "--sums", "split", "--row-chunk", hout_row_chunk,
        "--segment", str(segment) if segment is not None else "auto", "--max-minutes", "0",
    ]
    if extra:
        argv += extra
    if hout_rows is not None:
        argv += ["--rows", str(hout_rows)]
    if model_settings:
        argv += ["--model-settings", model_settings]
    if width_map:
        argv += ["--width-map", str(width_map)]
    if offload_argv:
        argv += list(offload_argv)
    return argv


def _build_hout_waves_plan(
    *, work_dir: Path, hout_dir: Path, model_dir: Path, effective_text_dir: Path,
    gpus: list[str], stage_device: str, threads: int, hout_row_chunk: str,
    hout_rows: int | None, n_est_rows: int, n_apps: int, seq_len: int, hidden_size: int,
    hc_mult: int, is_looped: bool, model_settings: str | None, has_history: bool = False,
    carry_mult: int | None = None, segment: int = 1, free_bytes_override: int | None = None,
    defer_disk_error: bool = False, offload_argv: list[str] | None = None,
    width_map: str | None = None, segment_arg: str | None = None,
    max_host_ram_bytes: int | None = None, max_layer_params: int = 0,
    is_moe: bool = False, offload_mode: str = "auto",
    max_gram_dim: int = 0, free_vram_bytes_override: int | None = None,
) -> dict | None:
    """Build disk-bounded sequential multi-wave ``hout`` plan when ``--row-chunk off`` exceeds free disk or N GPUs > 1."""
    n_rows_i = max(1, int(n_est_rows))
    n_waves, wave_spans, deferred_err = 1, [(0, n_rows_i)], None

    if hout_row_chunk == "off":
        per_row_b = _hout_scratch_per_row_bytes(
            n_apps=n_apps, seq_len=seq_len, hidden_size=hidden_size, hc_mult=hc_mult,
            is_looped=is_looped, has_history=has_history, carry_mult=carry_mult, segment=segment,
        )
        free_b = _free_disk_bytes(work_dir) if free_bytes_override is None else int(free_bytes_override)
        if free_b is not None:
            if per_row_b > int(0.85 * free_b):
                msg = (
                    f"insufficient scratch disk for hout (--row-chunk off): even 1 row needs "
                    f"~{per_row_b / 1e9:.2f} GB, free disk at {work_dir} is {free_b / 1e9:.2f} GB"
                )
                if defer_disk_error:
                    deferred_err = msg
                else:
                    raise QuantizeError(msg)
            elif per_row_b * n_rows_i > int(0.55 * free_b):
                max_wave_rows = max(1, int(0.50 * free_b) // per_row_b)
                n_waves = max(1, int(math.ceil(n_rows_i / float(max_wave_rows))))
                wave_spans = compute_row_ranges(n_rows_i, n_waves)

    if deferred_err is not None:
        return {"mode": "deferred_disk_error", "error": deferred_err}
    if n_waves == 1 and len(gpus) <= 1:
        return None

    n_parallel = max(1, len(gpus))
    if max_host_ram_bytes is not None and int(max_host_ram_bytes) > 0 and n_parallel > 1:
        layer_bf16_b = max(0, int(max_layer_params)) * 2
        will_offload = offload_mode == "always"
        if not will_offload and offload_mode == "auto" and is_moe and layer_bf16_b > 0:
            free_vram = free_vram_bytes_override
            if free_vram is None and gpus:
                from fitq.convert.runtime.subprocess_orch import query_nvidia_smi_gpus
                smi = query_nvidia_smi_gpus()
                sel = [str(g) for g in gpus if str(g) in smi]
                if len(sel) == len(gpus):
                    free_vram = min(smi[gid][0] for gid in sel)
            if free_vram is not None and free_vram > 0:
                from fitq.budget.memory import hout_offload_vram_headroom_bytes
                g_dim = max(0, int(max_gram_dim))
                est_acc = (g_dim * g_dim + 4 * int(hidden_size) * int(hidden_size)) * 4 if g_dim > 0 else 0
                headroom = hout_offload_vram_headroom_bytes(hout_acc_bytes=est_acc, max_gram_dim=g_dim)
                usable_vram = max(0, int(free_vram) - headroom)
                will_offload = layer_bf16_b > usable_vram
            else:
                # Unknown free VRAM (e.g. ROCm without nvidia-smi): charge offload RAM conservatively.
                will_offload = True
        per_shard_ram = (6 << 30) + (layer_bf16_b if will_offload else 0)
        ram_budget = max(1, int(int(max_host_ram_bytes) * 0.85))
        n_parallel = min(n_parallel, max(1, ram_budget // per_shard_ram))
    waves, flat_shards, shard_dirs, used_gpus_set, global_idx = [], [], [], [], 0
    for w_idx, (wr0, wr1) in enumerate(wave_spans):
        w_count = wr1 - wr0
        sub_spans = compute_row_ranges(w_count, min(n_parallel, w_count))
        wave_shards: list[dict] = []
        for idx_g, (sr0, sr1) in enumerate(sub_spans):
            r0, r1 = wr0 + sr0, wr0 + sr1
            gid = gpus[idx_g] if gpus else None
            if gid is not None and gid not in used_gpus_set:
                used_gpus_set.append(gid)
            sdir = work_dir / f"hout_shard_{global_idx}"
            global_idx += 1
            shard_dirs.append(str(sdir))
            extra = ["--row-range", f"{r0}:{r1}"] + (["--mem-divisor", str(len(sub_spans))] if hout_row_chunk == "auto" else [])
            sh_spec = {
                "gpu": gid, "row_range": f"{r0}:{r1}", "out": str(sdir), "wave": w_idx,
                "argv": _hout_cmd(model_dir, effective_text_dir, sdir, "cuda:0" if gid is not None else stage_device,
                                  threads, hout_row_chunk, hout_rows, model_settings, offload_argv, extra,
                                  width_map=width_map, segment=segment_arg),
            }
            wave_shards.append(sh_spec)
            flat_shards.append(sh_spec)
        waves.append(wave_shards)

    merge_argv = ["--model", str(model_dir), "--text", str(effective_text_dir), "--out", str(hout_dir), "--threads", str(threads)]
    if hout_rows is not None:
        merge_argv += ["--rows", str(hout_rows)]
    if model_settings:
        merge_argv += ["--model-settings", model_settings]
    merge_argv += ["--merge", *shard_dirs]

    return {
        "mode": "row_range_merge", "gpus": used_gpus_set, "n_waves": len(waves),
        "waves": waves, "shards": flat_shards, "merge_argv": merge_argv,
        "wave_plan_params": {
            "work_dir": str(work_dir), "hout_dir": str(hout_dir), "model_dir": str(model_dir),
            "effective_text_dir": str(effective_text_dir), "all_gpus": list(gpus), "stage_device": stage_device,
            "threads": int(threads), "hout_row_chunk": hout_row_chunk, "n_apps": int(n_apps),
            "seq_len": int(seq_len), "hidden_size": int(hidden_size), "hc_mult": int(hc_mult),
            "has_history": bool(has_history), "carry_mult": carry_mult, "segment": int(max(1, segment)),
            "is_looped": bool(is_looped), "model_settings": model_settings, "offload_argv": list(offload_argv or ()),
            "width_map": width_map, "segment_arg": segment_arg,
            "max_host_ram_bytes": max_host_ram_bytes, "max_layer_params": int(max_layer_params),
            "is_moe": bool(is_moe), "offload_mode": str(offload_mode),
            "max_gram_dim": int(max_gram_dim),
        },
    }


def _compute_moe_tap_chunk(n_experts: int, n_gpus: int) -> int:
    """R8: Optimal multi-GPU MoE ``--tap-chunk`` (multiple of 16, bounded to [16, 64])."""
    return max(16, min(64, ((int(n_experts) // max(1, 2 * int(n_gpus))) // 16) * 16))


def _compute_moe_pipeline_depth(
    n_gpus: int,
    work_dir: Path,
    *,
    n_rows: int,
    seq_len: int,
    hidden_size: int,
    free_bytes_override: int | None = None,
) -> int:
    """Multi-GPU MoE ``--pipeline`` depth: ``max(3, n_gpus)`` when scratch disk permits, else bounded cleanly >= 2."""
    target = max(3, int(n_gpus))
    free_b = _free_disk_bytes(work_dir) if free_bytes_override is None else int(free_bytes_override)
    if free_b is None:
        return target
    per_layer_b = max(1, int(max(1, n_rows)) * int(max(1, seq_len)) * (int(max(1, hidden_size)) * 2 + 64))
    max_by_disk = max(2, int(0.35 * free_b) // per_layer_b)
    return max(2, min(target, max_by_disk))


def _compute_calib_bs(seq_len: int) -> int:
    """R9: Token-budget-safe ``--calib-bs`` so ``--seq-len > 4096`` never crashes driver.py."""
    return min(8, max(1, 32768 // max(1, int(seq_len))))


def _build_plan_with_automap(a: argparse.Namespace) -> tuple[dict, dict | None]:
    """Validate inputs and construct the deterministic multi-stage plan plus optional auto width-map doc."""
    try:
        model_dir = resolve_model_dir(a.model)
    except PlanError as e:
        raise QuantizeError(str(e)) from None
    cfg_path = model_dir / "config.json"
    if not model_dir.is_dir() or not cfg_path.is_file():
        raise QuantizeError(f"--model {model_dir}: directory with config.json not found")
    if a.width_map is not None and not Path(a.width_map).is_file():
        raise QuantizeError(f"--width-map {a.width_map}: file not found")
    if a.hout is not None and not Path(a.hout).is_dir():
        raise QuantizeError(f"--hout {a.hout}: directory not found")

    gpus = parse_gpus(getattr(a, "gpus", None))
    stage_device = "cuda:0" if gpus else a.device

    try:
        opts = parse_targeting_options(a)
    except PlanError as e:
        raise QuantizeError(str(e)) from None

    validate_targeting_opts(
        opts,
        width_map=a.width_map,
        require_context_for_vram=True,
        error_cls=QuantizeError,
    )
    if a.calib_rows is not None and int(a.calib_rows) < 1:
        raise QuantizeError(f"--calib-rows must be >= 1, got {a.calib_rows}")
    calib_bs = getattr(a, "calib_bs", None)
    if calib_bs is not None and (isinstance(calib_bs, bool) or int(calib_bs) < 1):
        raise QuantizeError(f"--calib-bs must be >= 1, got {calib_bs}")
    if getattr(a, "coverage_rows", None) is not None and int(a.coverage_rows) < 0:
        raise QuantizeError(f"--coverage-rows must be >= 0, got {a.coverage_rows}")
    raw_seq_len = getattr(a, "seq_len", 2048)
    if isinstance(raw_seq_len, str) and raw_seq_len.strip().lower() == "auto":
        req_seq_len: int | None = None
    else:
        if isinstance(raw_seq_len, bool):
            raise QuantizeError(f"--seq-len must be 'auto' or an integer >= 16, got {raw_seq_len!r}")
        try:
            req_seq_len = int(raw_seq_len)
        except (TypeError, ValueError):
            raise QuantizeError(f"--seq-len must be 'auto' or an integer >= 16, got {raw_seq_len!r}") from None
        if req_seq_len < 16:
            raise QuantizeError(f"--seq-len must be >= 16, got {req_seq_len}")
    raw_sens_mt = getattr(a, "sensitivity_max_tokens", "1024")
    if isinstance(raw_sens_mt, str) and raw_sens_mt.strip().lower() == "auto":
        sens_max_tokens_arg: str = "auto"
    else:
        if raw_sens_mt is None:
            sens_max_tokens_arg = "1024"
        elif isinstance(raw_sens_mt, bool):
            raise QuantizeError(f"--sensitivity-max-tokens must be 'auto' or an integer >= 2, got {raw_sens_mt!r}")
        else:
            try:
                smt_i = int(raw_sens_mt)
            except (TypeError, ValueError):
                raise QuantizeError(f"--sensitivity-max-tokens must be 'auto' or an integer >= 2, got {raw_sens_mt!r}") from None
            if smt_i < 2:
                raise QuantizeError(f"--sensitivity-max-tokens must be >= 2, got {smt_i}")
            sens_max_tokens_arg = str(smt_i)
    if int(a.threads) < 1:
        raise QuantizeError(f"--threads must be >= 1, got {a.threads}")
    if getattr(a, "max_hours", None) is not None and not (math.isfinite(float(a.max_hours)) and float(a.max_hours) > 0):
        raise QuantizeError(f"--max-hours must be > 0 and finite, got {a.max_hours} (leave it out for no time limit)")
    if getattr(a, "low_disk", False) and a.keep_work:
        raise QuantizeError(
            "--low-disk and --keep-work are mutually exclusive: --low-disk deletes layer checkpoints during final assembly"
        )
    offload_mode = str(getattr(a, "offload_experts", "auto") or "auto")
    offload_chunk = getattr(a, "offload_expert_chunk", None)
    if offload_chunk is not None and int(offload_chunk) < 1:
        raise QuantizeError(f"--offload-expert-chunk must be >= 1, got {offload_chunk}")
    expert_source = str(getattr(a, "expert_source", "auto") or "auto").strip().lower()
    if expert_source not in ("auto", "mmap", "copy"):
        raise QuantizeError(f"--expert-source must be one of ('auto', 'mmap', 'copy'), got {expert_source!r}")
    pack_mode = str(getattr(a, "pack_mode", DEFAULT_PACK_MODE) or DEFAULT_PACK_MODE).strip().lower()
    if pack_mode not in ("pack", "single-doc"):
        raise QuantizeError(f"--pack-mode must be 'pack' or 'single-doc', got {pack_mode!r}")
    stream_wave_size = str(getattr(a, "stream_wave_size", "auto") or "auto").strip()
    if stream_wave_size.lower() == "auto":
        stream_wave_size = "auto"
    else:
        try:
            sw_i = int(stream_wave_size)
        except ValueError:
            raise QuantizeError(f"--stream-wave-size must be 'auto' or a positive integer, got {stream_wave_size!r}") from None
        if sw_i < 1:
            raise QuantizeError(f"--stream-wave-size must be >= 1, got {sw_i}")
        stream_wave_size = str(sw_i)
    clean_shard = str(getattr(a, "clean_shard", "auto") or "auto").strip()
    if clean_shard.lower() in ("auto", "off"):
        clean_shard = clean_shard.lower()
    else:
        cs_parts = clean_shard.split("/")
        if len(cs_parts) != 2 or not all(p.strip().isdigit() for p in cs_parts):
            raise QuantizeError(f"--clean-shard must be 'auto', 'off', or 'I/N', got {clean_shard!r}")
        cs_i, cs_n = int(cs_parts[0]), int(cs_parts[1])
        if not (0 <= cs_i < cs_n):
            raise QuantizeError(f"--clean-shard {clean_shard!r}: expected 0 <= I < N")
        if len(gpus) > 1:
            raise QuantizeError("--clean-shard I/N cannot be combined with multi-GPU --gpus (use --clean-shard auto|off)")
        clean_shard = f"{cs_i}/{cs_n}"
    raw_max_host_ram = getattr(a, "max_host_ram", None)
    max_host_ram_bytes: int | None = None
    if raw_max_host_ram is not None and str(raw_max_host_ram).strip() != "":
        from fitq.convert.runner import parse_byte_size
        try:
            max_host_ram_bytes = parse_byte_size(raw_max_host_ram)
        except ValueError as e:
            raise QuantizeError(f"--max-host-ram: {e}") from None
    offload_argv: list[str] = []
    if offload_mode != "auto":
        offload_argv += ["--offload-experts", offload_mode]
    if offload_chunk is not None:
        offload_argv += ["--offload-expert-chunk", str(int(offload_chunk))]
    if expert_source != "auto":
        offload_argv += ["--expert-source", expert_source]

    parsed_text, text_is_prebuilt, used_default_text, used_bundled_default = _validate_text_inputs(a.text, a.domain_weights)
    if used_default_text:
        if used_bundled_default:
            print(
                "[fitq quantize] no --text supplied; using bundled 7-domain default calibration corpus "
                "(agentic/code/chat/multilingual/stem/long_context/structured; pass --text for custom data)",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[fitq quantize] no --text supplied; using default public calibration dataset "
                f"{DEFAULT_CALIB_TEXT} (pass --text with domain-matched data for best quality)",
                file=sys.stderr,
                flush=True,
            )

    from fitq.convert.settings import SettingsError, for_model
    try:
        st = for_model(model_dir, opts["model_settings"])
    except SettingsError as e:
        raise QuantizeError(str(e)) from None

    out_dir = Path(a.out)
    out_res = out_dir.resolve()
    work_dir = Path(a.work) if a.work else out_res.with_name(out_res.name + ".work")

    # Inspect model headers via automap/memory (zero weights loaded)
    try:
        info = automap.inspect_model(model_dir, model_settings=opts["model_settings"])
    except automap.AutoMapError as e:
        raise QuantizeError(str(e)) from None

    total_params = info["total_params"]
    is_moe = bool(info["is_moe"] or st.moe)
    lp_info = info.get("loop_passes")
    is_looped = (
        any(int(v) > 1 for v in lp_info.values())
        if isinstance(lp_info, dict)
        else bool(lp_info)
    )

    enforce_prefer_speed_moe(opts["prefer_speed"], is_moe, error_cls=QuantizeError)

    quality = opts["quality"]
    runs_auto_sensitivity = (
        quality == "max" and opts["sensitivity"] is None and a.width_map is None and opts["bits"] is None
    )

    per_expert_opt = getattr(a, "per_expert", None)
    if per_expert_opt is True and not is_moe:
        raise QuantizeError("--per-expert is only supported on MoE models")
    if per_expert_opt is True and opts["sensitivity"] is None and not runs_auto_sensitivity:
        raise QuantizeError(
            "--per-expert requires per-domain routing counts from sensitivity "
            "(use --quality max, or pass --sensitivity DIR containing route_counts)"
        )

    # Auto mixed-width allocation when --vram, --target-gb, --bpw, or --sensitivity DIR is requested without --width-map
    auto_map_doc: dict | None = None
    auto_map_summary: dict | None = None
    effective_width_map: str | None = a.width_map
    needs_automap = (a.width_map is None) and (
        any(opts[k] is not None for k in ("vram_gib", "target_gb", "bpw"))
        or opts["sensitivity"] is not None
    )

    if needs_automap:
        eff_bpw = (
            4.0
            if (opts["bpw"] is None and opts["target_gb"] is None and opts["vram_gib"] is None)
            else opts["bpw"]
        )
        try:
            gen = automap.generate(
                model_dir,
                **build_automap_kwargs(
                    opts,
                    bpw=eff_bpw,
                    per_expert=per_expert_opt if (opts["sensitivity"] is not None or per_expert_opt is False) else None,
                    allow_lowbit=bool(a.allow_lowbit),
                ),
            )
        except (automap.AutoMapError, ValueError) as e:
            raise QuantizeError(str(e)) from None
        auto_map_doc = gen["width_map"]
        auto_map_path = work_dir / "auto_width_map.json"
        auto_map_summary = {**gen["summary"], "path": str(auto_map_path)}
        effective_width_map = str(auto_map_path)
        resolved_bits = automap.nearest_valid_bits(auto_map_summary["target_bpw"])
        sizing = {
            "mode": "auto_vram" if opts["vram_gib"] is not None else ("auto_target_gb" if opts["target_gb"] is not None else "auto_bpw"),
            "bits": resolved_bits,
            "target_bpw": auto_map_summary["target_bpw"],
            "predicted_bpw": auto_map_summary["predicted_bpw"],
            "predicted_gb": auto_map_summary["predicted_gb"],
            "text_gpu_vram_gib": auto_map_summary["text_gpu_vram_gib"],
            "auto_width_map": str(auto_map_path),
        }
    elif opts["bits"] is not None:
        norm = parse_bits(opts["bits"])
        sizing = {"mode": "uniform_bits", "bits": norm, "target_bpw": float(norm)}
    else:
        sizing = {"mode": "width_map" if a.width_map else "default", "bits": 4, "target_bpw": 4.0}

    # Up-front lowbit safety gate (> 1B params below 3-bit)
    needs_lowbit = False
    lowbit_params = 0
    if auto_map_summary is not None:
        needs_lowbit = bool(auto_map_summary.get("needs_lowbit", False))
        lowbit_params = int(auto_map_summary.get("lowbit_params", 0))
    elif a.width_map is None and float(sizing["bits"]) < 3.0 and (total_params or 0) > LOWBIT_GATE_WEIGHTS:
        needs_lowbit = True
        lowbit_params = int(total_params or 0)

    enforce_lowbit_gate(needs_lowbit, lowbit_params, bool(a.allow_lowbit), error_cls=QuantizeError)

    # D2: Automatic MoE expert coverage sampling when --coverage is omitted
    if is_moe:
        eff_coverage = a.coverage if a.coverage is not None else "auto"
    else:
        if a.coverage is not None:
            raise QuantizeError("--coverage is for MoE models only")
        eff_coverage = None

    # C6: Quality tier mapping (fast=onesided, standard=twosided, max=twosided+effort 2x[+sensitivity unless fixed])
    is_fixed_width = (opts["bits"] is not None or a.width_map is not None)
    rounding_mode = "onesided" if quality == "fast" else "twosided"
    raw_effort = getattr(a, "effort", None)
    if raw_effort is not None:
        eff_effort: str | None = str(raw_effort).strip()
        if not eff_effort:
            raise QuantizeError("--effort must be a non-empty effort label (e.g. 1x, 2x, keep<N>)")
        effort_auto = False
    elif quality == "max":
        eff_effort = "2x"
        effort_auto = True
    else:
        eff_effort = None
        effort_auto = False

    stages: list[dict] = []

    # Stage 0 (D1): Calibration text ingestion when --text is raw .jsonl / .txt / dir / cat=path / hf:dataset
    if a.calib_rows is not None:
        eff_calib_rows = int(a.calib_rows)
    elif is_moe:
        eff_calib_rows = DEFAULT_MOE_BASE_CALIB_ROWS
    elif quality == "max":
        eff_calib_rows = DEFAULT_DENSE_MAX_CALIB_ROWS
    else:
        eff_calib_rows = DEFAULT_DENSE_CALIB_ROWS

    from fitq.text.schema import detect_sparse_attention_threshold, recommended_seq_len

    hout_rows: int | None = None
    eff_base_rows: int = eff_calib_rows
    eff_extra_cov: int = 0
    s_sparse = detect_sparse_attention_threshold(model_dir)
    eff_seq_len: int = recommended_seq_len(model_dir, default=2048) if req_seq_len is None else int(req_seq_len)
    if text_is_prebuilt:
        effective_text_dir = Path(parsed_text[0][1])
        pre_total, pre_base, pre_seq_len = _peek_prebuilt_calib_meta(effective_text_dir)
        if pre_seq_len is not None:
            eff_seq_len = pre_seq_len
        if s_sparse is not None and eff_seq_len <= s_sparse:
            print(
                f"[fitq quantize] WARNING: sparse-indexer model has S_sparse={s_sparse} tokens, but effective "
                f"seq_len={eff_seq_len} <= {s_sparse} (attention stays in dense fallback); pass --seq-len auto or >= {recommended_seq_len(model_dir)} to activate sparse indexing.",
                file=sys.stderr, flush=True,
            )
        # P0-1: When prebuilt calib dir packs base + extra coverage rows for MoE auto-coverage,
        # hout MUST run on exact base_rows matching driver.py's calib_n!
        if is_moe and eff_coverage == "auto" and pre_base is not None:
            hout_rows = pre_base
            eff_base_rows = pre_base
            eff_extra_cov = max(0, pre_total - pre_base) if pre_total is not None else 0
        elif pre_total is not None:
            hout_rows = pre_total
            eff_base_rows = pre_total
        # Surface any recorded cross-document stitching in a prebuilt calibration manifest.
        try:
            _pm = json.loads((effective_text_dir / "manifest.json").read_text(encoding="utf-8"))
            _b_st = int(_pm.get("base_stitched_rows") or 0)
            if _b_st > 0:
                print(
                    f"[fitq quantize] WARNING: prebuilt calibration dir {effective_text_dir} contains "
                    f"{_b_st}/{_pm.get('base_rows', _pm.get('rows', '?'))} stitched base row(s) across document "
                    f"boundaries; on hybrid linear-attention/SSM models, prefer unbroken single-document rows >= {eff_seq_len} tokens.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass
    else:
        if s_sparse is not None and eff_seq_len <= s_sparse:
            print(
                f"[fitq quantize] WARNING: sparse-indexer model has S_sparse={s_sparse} tokens, but --seq-len={eff_seq_len} "
                f"<= {s_sparse} (attention stays in dense fallback); pass --seq-len auto or >= {recommended_seq_len(model_dir)} to activate sparse indexing.",
                file=sys.stderr, flush=True,
            )
        effective_text_dir = work_dir / "calib"
        hout_rows = eff_calib_rows
        eff_base_rows = eff_calib_rows
        if is_moe and eff_coverage == "auto":
            if getattr(a, "coverage_rows", None) is not None:
                eff_extra_cov = int(a.coverage_rows)
            elif a.calib_rows is None:
                eff_extra_cov = _auto_moe_coverage_rows(model_dir, eff_seq_len, eff_calib_rows)
            else:
                eff_extra_cov = eff_calib_rows
        else:
            eff_extra_cov = 0
        eff_domain_weights = (
            a.domain_weights
            if a.domain_weights is not None
            else (dict(text_ingest.DEFAULT_CALIB_DOMAIN_WEIGHTS) if used_bundled_default else None)
        )
        eff_text_specs = list(a.text) if a.text else [parsed_text[0][1]]
        ingest_meta = {
            "specs": eff_text_specs,
            "model": str(model_dir),
            "out": str(effective_text_dir),
            "rows": eff_calib_rows,
            "extra_coverage_rows": eff_extra_cov,
            "seq_len": eff_seq_len,
            "domain_weights": eff_domain_weights,
            "pack_mode": pack_mode,
            "no_stitch": bool(getattr(a, "no_stitch", False)),
            "pad_coverage_from_default": not bool(getattr(a, "no_coverage_pad", False)),
            "trust_remote_code": bool(getattr(a, "trust_remote_code", False)),
        }
        stages.append({
            "name": "ingest",
            "module": "fitq.text.ingest",
            "argv": ["--json-config", json.dumps(ingest_meta, sort_keys=True)],
            "config": ingest_meta,
        })

    # Optional sensitivity + plan_map stages when --quality max is chosen without precomputed --sensitivity DIR
    if runs_auto_sensitivity:
        sens_dir = work_dir / "sensitivity"
        sens_mode = str(opts["sensitivity_mode"])
        sens_pair = str(opts["probe_pair"])
        def _sens_cmd(out_p: Path, dev_s: str, extra: list[str] | None = None) -> list[str]:
            cmd = ["--model", str(model_dir), "--text", str(effective_text_dir), "--out", str(out_p),
                   "--device", dev_s, "--sensitivity-mode", sens_mode]
            if sens_mode == "2pt-fp32":
                cmd += ["--probe-pair", sens_pair]
            if sens_max_tokens_arg != "1024":
                cmd += ["--max-tokens", sens_max_tokens_arg]
            if stream_wave_size != "auto":
                cmd += ["--stream-wave-size", stream_wave_size]
            if max_host_ram_bytes is not None:
                cmd += ["--max-host-ram", str(max_host_ram_bytes)]
            if opts.get("single_node"):
                cmd.append("--single-node")
            if int(opts.get("tp_safe", 1) or 1) > 1:
                cmd += ["--tp-safe", str(int(opts["tp_safe"]))]
            cmd += [*(extra or ()), "--route-rows", "auto"]
            if opts["model_settings"]:
                cmd += ["--model-settings", opts["model_settings"]]
            return cmd + list(offload_argv)

        single_extra = (
            ["--clean-shard", clean_shard, "--clean-cache", str(sens_dir / "clean_cache")]
            if clean_shard not in ("auto", "off")
            else None
        )
        sens_stage: dict = {"name": "sensitivity", "module": "fitq.budget.auto_sensitivity", "argv": _sens_cmd(sens_dir, stage_device, single_extra)}
        if len(gpus) > 1:
            n_g = len(gpus)
            clean_cache_dir = sens_dir / "clean_cache"
            shard_specs, shard_dirs = [], []
            for idx_g, gid in enumerate(gpus):
                sdir = sens_dir / f"shard_{idx_g}"
                shard_dirs.append(str(sdir))
                shard_specs.append({
                    "gpu": gid, "out": str(sdir), "shard": f"{idx_g}/{n_g}",
                    "argv": _sens_cmd(sdir, "cuda:0", ["--shard", f"{idx_g}/{n_g}", "--clean-cache", str(clean_cache_dir)]),
                })
            sens_stage["multi_gpu"] = {
                "mode": "shard_merge", "gpus": list(gpus), "clean_cache_dir": str(clean_cache_dir),
                **({"clean_shard": "off"} if clean_shard == "off" else {}),
                "clean_argv": _sens_cmd(sens_dir, "cuda:0", ["--clean-cache", str(clean_cache_dir), "--clean-only"]),
                "shards": shard_specs, "merge_argv": ["--merge", *shard_dirs, "--out", str(sens_dir)],
            }
        stages.append(sens_stage)

        plan_map_out = Path(effective_width_map) if effective_width_map else (work_dir / "auto_width_map.json")
        effective_width_map = str(plan_map_out)
        pm_bpw = opts["bpw"] if (opts["bpw"] is not None or opts["target_gb"] is not None or opts["vram_gib"] is not None) else 4.0
        plan_map_cfg = {
            **build_automap_kwargs(opts, bpw=pm_bpw, sensitivity_dir=str(sens_dir), allow_lowbit=bool(a.allow_lowbit)),
            "model": str(model_dir), "out_map": str(plan_map_out),
            "out_result": str(work_dir / "plan_map_result.json"), "per_expert": per_expert_opt,
        }
        plan_map_cfg.pop("alloc", None)
        stages.append({
            "name": "plan_map", "module": "fitq.budget.automap",
            "argv": ["--json-config", json.dumps(plan_map_cfg, sort_keys=True)], "config": plan_map_cfg,
        })

    # Stage 1: H_out statistics (skipped on --quality fast or when precomputed --hout is provided)
    hout_dir = Path(a.hout) if a.hout else (work_dir / "hout")
    hout_built_here = rounding_mode == "twosided" and a.hout is None
    n_est_rows = hout_rows if hout_rows is not None else eff_calib_rows
    n_layers_i = int(info.get("n_layers") or 1)
    lp_dict = lp_info if isinstance(lp_info, dict) else {}
    n_apps_i = int(info.get("n_apps") or sum(int(lp_dict.get(l, 1)) for l in range(n_layers_i)))
    hc_mult = int(info.get("hc_mult") or 1)
    has_history = bool(info.get("has_history", False))
    carry_mult = info.get("carry_mult")
    if hout_built_here:
        h_dim_i = int(info.get("hidden_size") or 4096)
        est_hout_seg = _estimate_hout_segment(
            n_layers=n_layers_i, hidden_size=h_dim_i, total_params=int(total_params or 0),
            is_looped=is_looped, has_history=has_history, is_moe=is_moe,
            max_gram_dim=int(info.get("max_linear_dim") or 0),
            gpus=gpus, stage_device=stage_device,
        )
        hout_row_chunk = _select_hout_row_chunk(
            work_dir, n_layers=n_layers_i, hidden_size=h_dim_i, n_rows=n_est_rows, seq_len=eff_seq_len,
            is_looped=is_looped, has_history=has_history, hc_mult=hc_mult, carry_mult=carry_mult,
            n_apps=n_apps_i, segment=est_hout_seg,
        )
        hout_argv = _hout_cmd(
            model_dir, effective_text_dir, hout_dir, stage_device, int(a.threads),
            hout_row_chunk, hout_rows, opts["model_settings"], offload_argv,
            width_map=effective_width_map, segment=a.hout_segment,
        )
        hout_stage: dict = {"name": "hout", "module": "fitq.convert.hout", "argv": hout_argv}
        mg_hout = _build_hout_waves_plan(
            work_dir=work_dir, hout_dir=hout_dir, model_dir=model_dir, effective_text_dir=effective_text_dir,
            gpus=gpus, stage_device=stage_device, threads=int(a.threads), hout_row_chunk=hout_row_chunk,
            hout_rows=hout_rows, n_est_rows=n_est_rows, n_apps=n_apps_i, seq_len=eff_seq_len,
            hidden_size=h_dim_i, hc_mult=hc_mult, is_looped=is_looped, model_settings=opts["model_settings"],
            has_history=has_history, carry_mult=carry_mult, segment=est_hout_seg,
            defer_disk_error=(not bool(a.dry_run)) and (work_dir / "pipeline_state.json").is_file(),
            offload_argv=offload_argv,
            width_map=effective_width_map, segment_arg=a.hout_segment,
            max_host_ram_bytes=max_host_ram_bytes,
            max_layer_params=int(info.get("max_layer_params") or 0),
            is_moe=is_moe, offload_mode=offload_mode,
            max_gram_dim=int(info.get("max_linear_dim") or 0),
        )
        if mg_hout is not None:
            if mg_hout.get("mode") == "deferred_disk_error":
                hout_stage["disk_error"] = mg_hout["error"]
            else:
                hout_stage["multi_gpu"] = mg_hout
        stages.append(hout_stage)

    # Stage 2: FITQ 1.0 conversion
    head_default = rules.HEAD_FAST_DEFAULT if info.get("lm_head_16_aligned", True) else "int8row"
    head_width = str(auto_map_summary.get("head_width") or head_default) if auto_map_summary is not None else head_default
    conv_out, conv_work = out_dir, work_dir
    eff_calib_bs = _compute_calib_bs(eff_seq_len)
    if calib_bs is not None:
        eff_calib_bs = min(eff_calib_bs, int(calib_bs))
    conv_argv = [
        "--model", str(model_dir), "--text", str(effective_text_dir), "--bits", str(sizing["bits"]),
        "--format", "1.0", "--out", str(conv_out), "--work", str(conv_work),
        "--device", stage_device, "--threads", str(a.threads), "--calib-bs", str(eff_calib_bs),
        "--rounding", rounding_mode, "--protect", "auto", "--head", head_width,
        "--vision", _VISION_TO_DRIVER[opts["vision"]], "--mtp", _MTP_TO_DRIVER[opts["mtp"]],
        "--quality-rows", "0", "--keep-work" if a.keep_work else "--defer-work-cleanup",
    ]
    if opts["embedding"] != "int8row":
        conv_argv += ["--embedding", opts["embedding"]]
    if getattr(a, "low_disk", False):
        conv_argv.append("--low-disk")
    if getattr(a, "allow_converter_upgrade", False):
        conv_argv.append("--allow-converter-upgrade")
    if offload_argv:
        conv_argv += offload_argv
    if is_moe and not is_looped:
        conv_argv.append("--capture-spill")
    if info.get("has_table"):
        conv_argv += ["--table", opts["table"]]
    if opts["model_settings"]:
        conv_argv += ["--model-settings", opts["model_settings"]]
    if eff_coverage is not None:
        conv_argv += ["--coverage", str(eff_coverage)]
        if is_moe and eff_coverage == "auto":
            if eff_base_rows > 0:
                conv_argv += ["--moe-cover-cap", f"{1.0 + float(eff_extra_cov) / float(eff_base_rows):.12g}"]
            if (d_in_cov := int(info.get("hidden_size") or 0)) > 0:
                conv_argv += ["--moe-cover-n", str(max(256, 2 * d_in_cov))]
    if rounding_mode == "twosided":
        conv_argv += ["--hout", str(hout_dir)]
        if hout_built_here:
            conv_argv += ["--hout-sums", "split", "--hout-internal"]
        elif (man_h := Path(hout_dir) / "manifest.json").is_file():
            try:
                h_doc = json.loads(man_h.read_text(encoding="utf-8"))
                h_sums = (h_doc.get("arith") or {}).get("sums") if isinstance(h_doc, dict) else None
                if h_sums in ("split", "bf16"):
                    conv_argv += ["--hout-sums", str(h_sums)]
            except (OSError, json.JSONDecodeError):
                pass
    if effective_width_map:
        conv_argv += ["--width-map", str(effective_width_map)]
    has_split_groups = bool(auto_map_summary is not None and auto_map_summary.get("per_expert"))
    if not has_split_groups and a.width_map is not None:
        try:
            wm_doc = json.loads(Path(a.width_map).read_text(encoding="utf-8"))
            wm_groups = wm_doc.get("groups") if isinstance(wm_doc, dict) else None
            if isinstance(wm_groups, dict):
                has_split_groups = any(re.search(r"\.experts\.\d+\.(gate_up|down)$", str(k)) for k in wm_groups)
        except (OSError, json.JSONDecodeError):
            pass
    if has_split_groups:
        conv_argv.append("--allow-split-groups")
    if a.allow_lowbit or needs_lowbit:
        conv_argv.append("--allow-lowbit")
    if opts.get("single_node"):
        conv_argv.append("--single-node")
    if int(opts.get("tp_safe", 1) or 1) > 1:
        conv_argv += ["--tp-safe", str(int(opts["tp_safe"]))]
    applied_effort: str | None = None
    if eff_effort is not None:
        base_code = default_code(sizing["bits"])
        eff_supported = (eff_effort == "2x" and base_code in ASYM_MAX_EFFORT) or (
            base_code is not None and effort_ok(base_code, eff_effort)
        )
        if (not effort_auto) or eff_supported:
            conv_argv += ["--effort", eff_effort]
            applied_effort = eff_effort

    conv_stage: dict = {"name": "convert", "module": "fitq.convert.driver", "argv": conv_argv}
    if effort_auto:
        conv_stage["effort_auto"] = True
    if is_looped:
        eff_carry_i = max(1, int(carry_mult)) if carry_mult is not None else max(hc_mult, 9)
        h_dim_l = int(info.get("hidden_size") or 4096)
        conv_stage["looped_scratch_bytes"] = int(
            (max(0, n_apps_i - n_layers_i) + 2 * eff_carry_i) * n_est_rows * eff_seq_len * h_dim_l * 2
        )
    if len(gpus) > 1:
        cap_shards = ["--capture-shards", str(len(gpus))]
        if is_looped and not is_moe:
            conv_stage["multi_gpu"] = {
                "mode": "looped_single_gpu", "gpus": [gpus[0]], "all_gpus": list(gpus),
                "note": "looped dense conversion runs serially on 1 GPU; H_out and sensitivity use all N GPUs",
            }
        else:
            n_exp = int(info.get("n_experts") or 0)
            tap_extra = ["--tap-chunk", str(_compute_moe_tap_chunk(n_exp, len(gpus)))] if (is_moe and n_exp > 0) else []
            if is_moe and not is_looped:
                pipe_k = _compute_moe_pipeline_depth(
                    len(gpus),
                    conv_work,
                    n_rows=eff_base_rows + eff_extra_cov,
                    seq_len=eff_seq_len,
                    hidden_size=int(info.get("hidden_size") or 4096),
                )
                mg_mode, lead_tail, work_tail = (
                    "moe_lead_workers",
                    ["--pipeline", str(pipe_k), "--lead-claim-idle-min", "0", "--lead-claim-grace-min", "0"],
                    [],
                )
            elif not is_looped:
                mg_mode, lead_tail, work_tail = "dense_lead_workers", [], []
            else:
                mg_mode, lead_tail, work_tail = "looped_moe_lead_workers", ["--capture-spill"], ["--capture-spill"]
            conv_stage["multi_gpu"] = {
                "mode": mg_mode, "gpus": list(gpus), "work_dir": str(conv_work),
                "lead": {"gpu": gpus[0], "argv": [*conv_argv, *tap_extra, "--expert-workers", *cap_shards, *lead_tail]},
                "workers": [{"gpu": gid, "argv": [*conv_argv, *tap_extra, "--worker", *cap_shards, *work_tail]} for gid in gpus[1:]],
            }
    stages.append(conv_stage)
    stages.append({"name": "verify", "module": "fitq.verify", "argv": [str(out_dir), "--write-sha256"]})

    plan = {
        "format": "fitq-quantize-plan/2", "model": str(model_dir), "model_settings": st.name,
        "moe": is_moe, "looped": is_looped, "total_params": total_params, "quality": quality,
        "sensitivity_mode": opts["sensitivity_mode"], "probe_pair": opts["probe_pair"],
        "effort": applied_effort, "prefer_speed": opts["prefer_speed"], "vision": opts["vision"],
        "mtp": opts["mtp"], "embedding": opts["embedding"], "table": opts["table"],
        **({"role_widths": opts["role_widths"]} if opts.get("role_widths") else {}),
        "tp_safe": opts["tp_safe"], "gpus": gpus,
        "coverage": eff_coverage, "sizing": sizing, "fitq_format": "1.0", "out": str(out_dir),
        "work": str(work_dir), "keep_work": bool(a.keep_work), "low_disk": bool(getattr(a, "low_disk", False)),
        **({"max_host_ram_bytes": max_host_ram_bytes} if max_host_ram_bytes is not None else {}),
        "stages": stages,
    }
    if auto_map_summary is not None:
        plan["auto_width_map"] = auto_map_summary

    if not opts["quality_explicit"]:
        eff_str = f"{applied_effort} effort" if applied_effort else "1x effort"
        if is_fixed_width:
            q_hdr = f"quality=max + {eff_str} (default for fixed --bits/--width-map: two-sided Hessians + {eff_str}, no sensitivity scan"
        elif opts["sensitivity"] is not None:
            q_hdr = f"quality=max (default — highest quality: reusing --sensitivity + two-sided Hessians + {eff_str}"
        else:
            q_hdr = f"quality=max (default — highest quality: sensitivity allocation + two-sided Hessians + {eff_str}"
        print(f"[fitq quantize] {q_hdr}; pass --quality standard or --quality fast for quicker runs)", file=sys.stderr, flush=True)
    if (la_warn := _linear_attention_dependency_warning(st, info.get("config"))):
        print(f"[fitq quantize] {la_warn}", file=sys.stderr, flush=True)
    return plan, auto_map_doc


def build_plan(a: argparse.Namespace) -> dict:
    """Validate inputs and construct the deterministic multi-stage execution plan (no filesystem side effects)."""
    plan, _ = _build_plan_with_automap(a)
    return plan


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq quantize",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g_io = p.add_argument_group("Model & Output")
    g_io.add_argument("--model", required=True, help="Local Hugging Face model directory or Hub repo ID (e.g. Qwen/Qwen3-8B)")
    g_io.add_argument("--out", required=True, help="Output FITQ model folder (model.fitq + tokenizer/configs)")
    g_io.add_argument("--text", action="append", default=None, metavar="SRC",
                      help="Calibration text: packed dir, .jsonl/.jsonl.gz/.txt file, dir, category=path.jsonl, or hf:dataset "
                           "(repeatable; default: bundled 7-domain calibration corpus)")

    g_hw = p.add_argument_group("Target Serving Hardware / Size")
    g_exec = p.add_argument_group("Conversion Execution")
    g_adv = p.add_argument_group("Advanced")

    add_targeting_arguments(p, hw_group=g_hw, opt_group=g_io, adv_group=g_adv)

    g_exec.add_argument("--gpus", default=None, metavar="SPEC",
                        help="GPUs to convert on: comma-separated IDs (e.g. 0,1,2,3) or 'auto'")
    g_exec.add_argument("--calib-rows", type=int, default=None,
                        help="Base calibration rows to pack from plain text (default: auto — 256 dense max [default], 128 dense standard/fast & MoE)")
    g_exec.add_argument("--calib-bs", type=int, default=None,
                        help="Upper limit on rows per conversion forward batch (default: automatic sizing)")
    g_exec.add_argument("--coverage-rows", type=int, default=None,
                        help="Extra MoE coverage pool rows to pack from plain text (default: auto-sized from expert count)")
    g_exec.add_argument("--seq-len", default="2048", metavar="auto|N",
                        help="Sequence length per packed calibration row: integer >= 16 (default: 2048) or opt-in 'auto' (>= 4096 on sparse-indexer models)")
    g_exec.add_argument("--domain-weights", default=None, metavar="CAT=W,...",
                        help="Optional category weights for plain text ingestion (e.g. code=0.6,chat=0.4)")
    g_exec.add_argument("--pack-mode", default=DEFAULT_PACK_MODE, choices=("pack", "single-doc"),
                        help="Calibration row packing mode: single-doc (default — 1 doc/row with right-padding & "
                             "exact valid_mask, zero cross-document seams) or pack (opt-in fixed-length concatenation "
                             "for faster runs)")
    g_exec.add_argument("--no-stitch", action="store_true",
                        help="Refuse to concatenate short documents across row boundaries during text ingestion "
                             "(recommended for hybrid linear-attention/SSM models)")
    g_exec.add_argument("--no-coverage-pad", action="store_true",
                        help="MoE only: refuse instead of padding missing extra coverage rows from bundled default_calib "
                             "when custom --text has fewer rows than base + coverage")
    g_exec.add_argument("--dry-run", action="store_true", help="Validate inputs and print the stage plan JSON without running")

    g_adv.add_argument("--sensitivity-max-tokens", default="1024", metavar="auto|N",
                       help="Tokens per row passed to auto_sensitivity: integer >= 2 (default: 1024) or opt-in 'auto' (> S_sparse on sparse-indexer models)")
    g_adv.add_argument("--effort", default=None, metavar="EFFORT",
                       help="Search effort label for trellis codes: 1x, 2x (asymmetric max effort: t2=2048, "
                            "t2p5=1024, t3=512 constrained, t3p5..t6=1024 dense / 512 routed), or keep<N> "
                            "(default: 2x on default/--quality max, 1x on explicit --quality standard/fast)")
    g_adv.add_argument("--width-map", default=None, help="Optional explicit mixed-width map (from 'fitq plan --write-map')")
    g_adv.add_argument("--hout", default=None, help="Precomputed H_out statistics dir (skips hout stage)")
    g_adv.add_argument("--hout-segment", default=None, metavar="auto|N",
                       help="Layers per hout backward step: 'auto' (default, VRAM-estimated) or a positive "
                            "integer N. Force a smaller N when hout's backward pass OOMs on a tight-VRAM card; "
                            "segment size only schedules memory (on ROCm, segment 1 vs 4 matched to fp32 rounding on Qwen3-0.6B). "
                            "'auto' sizes from free VRAM within any PyTorch memory-fraction cap; its per-layer "
                            "estimate was ~3x low on Qwen3-0.6B, so a tight card may still need N. It may be changed on "
                            "a rerun, but a hout already under way keeps the size it began with: delete its "
                            "folder (<work>/hout, or <work>/hout_shard_* on several GPUs) to restart only hout "
                            "with the new N.")
    g_adv.add_argument("--no-per-expert", action="store_false", dest="per_expert", default=None,
                       help="MoE only: disable per-expert mixed widths even when sensitivity routing counts are present")
    g_adv.add_argument("--coverage", default=None, help="MoE coverage override: DIR | auto (default on MoE) | none")
    g_adv.add_argument("--work", default=None, help="Work directory (default: <out>.work)")
    g_adv.add_argument("--max-hours", type=float, default=None, metavar="H",
                       help="Stop after about H hours and exit 3 (resumable): hout and convert stop at their next\n"
                            "checkpoint (a finished layer) inside the budget, and no new stage starts once it is used\n"
                            "up (multi-GPU hout: every shard, and no new wave). Rerun the same command (the same or\n"
                            "another --max-hours) to continue. Not part of the plan signature. H > 0. The ingest,\n"
                            "sensitivity and verify stages run to their end once started.")
    g_adv.add_argument("--keep-work", action="store_true", help="Keep work directory after verified completion")
    g_adv.add_argument("--low-disk", action="store_true",
                       help="Delete each work/layers/*.pt checkpoint immediately after copying it into model.fitq "
                            "(disables crash-resume during final assembly; cannot be combined with --keep-work)")
    g_adv.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                       help="Within-layer MoE expert CPU offload: auto (default, triggers only when a layer's experts "
                            "exceed GPU VRAM headroom) | always | never")
    g_adv.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                       help="Experts per GPU transfer chunk when --offload-experts is active (default: auto <= 4 GiB/chunk)")
    g_adv.add_argument("--expert-source", default="auto", choices=("auto", "mmap", "copy"),
                       help="Host backing for offloaded MoE experts: auto (default — mmap on POSIX when supported, else copy) | mmap | copy")
    g_adv.add_argument("--stream-wave-size", default="auto", metavar="auto|N",
                       help="Max concurrent propagated streams per sensitivity wave: auto (default) or positive integer")
    g_adv.add_argument("--clean-shard", default="auto", metavar="auto|off|I/N",
                       help="Sensitivity clean-cache sharding: auto (default — row-sharded across multi-GPU), off, or explicit I/N")
    g_adv.add_argument("--max-host-ram", default=None, metavar="SIZE",
                       help="Optional host RAM ceiling for this run (e.g. 64G, 48GiB), capping sensitivity stream RAM budget on shared servers")
    g_adv.add_argument("--allow-lowbit", action="store_true", help="Allow >1B weights at 2/2.5-bit")
    g_adv.add_argument("--allow-converter-upgrade", action="store_true",
                       help="Allow resuming an existing --work directory after a converter code update when only package hashes differ")
    g_adv.add_argument("--device", default="cuda", help="Target device when --gpus is omitted (default: cuda)")
    g_adv.add_argument("--threads", type=int, default=6, help="CPU worker threads (default: 6)")
    g_adv.add_argument("--trust-remote-code", action="store_true",
                       help="Allow executing custom modeling/tokenizer code from Hugging Face checkpoints")

    # Hidden backward-compatible / non-Day-1 flags (accepted silently)
    p.add_argument("--per-expert", action="store_true", dest="per_expert", default=None, help=argparse.SUPPRESS)
    return p


def _run_ingest_stage(stage: dict) -> int:
    cfg = stage["config"]
    try:
        res = text_ingest.ingest_calibration_text(
            cfg["specs"],
            cfg["model"],
            cfg["out"],
            rows=cfg["rows"],
            extra_coverage_rows=cfg["extra_coverage_rows"],
            seq_len=cfg["seq_len"],
            domain_weights=cfg["domain_weights"],
            pack_mode=str(cfg.get("pack_mode", DEFAULT_PACK_MODE)),
            no_stitch=bool(cfg.get("no_stitch", False)),
            pad_coverage_from_default=bool(cfg.get("pad_coverage_from_default", True)),
            trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        )
        man = res["manifest"]
        unb = int(man.get("unbroken_rows", man["rows"]))
        st = int(man.get("stitched_rows", 0))
        base_st = int(man.get("base_stitched_rows", 0))
        cov_pad = int(man.get("coverage_padded_rows", 0))
        pad_suffix = f", coverage_padded={cov_pad}" if cov_pad > 0 else ""
        print(
            f"[fitq quantize] ingested {man['rows']}x{man['seq_len']} calibration rows "
            f"(unbroken={unb}, stitched={st}{pad_suffix}) -> {res['dir']}",
            flush=True,
        )
        if st > 0:
            print(
                f"[fitq quantize] WARNING: calibration text had too few single documents >= {man['seq_len']} tokens "
                f"and stitched {st}/{man['rows']} row(s) across EOS boundaries (base_stitched={base_st}/{man['base_rows']}). "
                f"On hybrid linear-attention/SSM models (e.g. DeltaNet/Mamba), cross-document stitching can degrade "
                f"calibration quality — provide longer documents >= {man['seq_len']} tokens, lower --seq-len, or pass --no-stitch.",
                file=sys.stderr,
                flush=True,
            )
        return 0
    except text_ingest.IngestError as e:
        print(f"fitq quantize: text ingest failed: {e}", file=sys.stderr)
        return 2


def _run_plan_map_stage(stage: dict) -> int:
    """Re-run unified ``automap.generate(..., alloc='sensitivity')`` after ``auto_sensitivity`` completes."""
    cfg = stage["config"]
    try:
        gen = automap.generate(
            Path(cfg["model"]),
            **build_automap_kwargs(
                cfg,
                alloc="sensitivity",
                sensitivity_dir=Path(cfg["sensitivity_dir"]),
                per_expert=cfg.get("per_expert"),
                allow_lowbit=bool(cfg.get("allow_lowbit", False)),
            ),
        )
        s = gen["summary"]
        enforce_lowbit_gate(
            bool(s.get("needs_lowbit")),
            int(s.get("lowbit_params", 0)),
            bool(cfg.get("allow_lowbit", False)),
            error_cls=automap.AutoMapError,
        )
        automap.write_width_map(gen["width_map"], Path(cfg["out_map"]))
        result_rec = {
            "head_width": str(s.get("head_width") or rules.HEAD_FAST_DEFAULT),
            "bits": automap.nearest_valid_bits(s["target_bpw"]),
            "needs_lowbit": bool(s.get("needs_lowbit", False)),
            "per_expert": bool(s.get("per_expert", False)),
            "predicted_bpw": s["predicted_bpw"],
            "predicted_gb": s["predicted_gb"],
        }
        atomic_write_json(Path(cfg["out_result"]), result_rec, indent=2, sort_keys=True, trailing_newline=True)
        print(
            f"[fitq quantize] sensitivity plan_map -> {cfg['out_map']} "
            f"(bpw={s['predicted_bpw']:.2f}, head={result_rec['head_width']}, per_expert={result_rec['per_expert']})",
            flush=True,
        )
        return 0
    except (automap.AutoMapError, ValueError, OSError) as e:
        print(f"fitq quantize: plan_map failed: {e}", file=sys.stderr)
        return 2


def _patch_convert_argv_from_plan_map(
    argv: list[str],
    result_path: Path,
    *,
    required: bool = False,
    effort_auto: bool = False,
) -> list[str]:
    """Update ``convert`` stage ``--head`` / ``--bits`` / ``--allow-lowbit`` / ``--allow-split-groups`` from ``plan_map_result.json``."""
    if not result_path.is_file():
        if required:
            raise QuantizeError(
                f"plan_map stage completed but expected result file {result_path} is missing; "
                f"refusing to launch convert with unpatched arguments"
            )
        return list(argv)
    rec = json.loads(result_path.read_text(encoding="utf-8"))
    out = list(argv)
    head_w = rec.get("head_width")
    if head_w:
        if "--head" in out:
            out[out.index("--head") + 1] = str(head_w)
        else:
            out += ["--head", str(head_w)]
    if rec.get("bits") is not None and "--bits" in out:
        out[out.index("--bits") + 1] = str(rec["bits"])
        if effort_auto:
            new_code = default_code(rec["bits"])
            if "--effort" in out:
                e_idx = out.index("--effort")
                cur_eff = out[e_idx + 1]
                cur_ok = (cur_eff == "2x" and new_code in ASYM_MAX_EFFORT) or (
                    new_code is not None and effort_ok(new_code, cur_eff)
                )
                if not cur_ok:
                    del out[e_idx : e_idx + 2]
            elif new_code is not None and (new_code in ASYM_MAX_EFFORT or effort_ok(new_code, "2x")):
                out += ["--effort", "2x"]
    if rec.get("needs_lowbit") and "--allow-lowbit" not in out:
        out.append("--allow-lowbit")
    if rec.get("per_expert") and "--allow-split-groups" not in out:
        out.append("--allow-split-groups")
    return out


def _patch_hout_rows_from_ingest(stage: dict, text_dir: Path) -> dict:
    """If ingested text produced fewer base_rows than requested ``--calib-rows``, patch ``--rows`` & ``--row-range``."""
    _, actual_base = _peek_prebuilt_calib_rows(text_dir)
    if actual_base is None:
        return stage
    st = dict(stage)
    argv = list(stage["argv"])
    if "--rows" in argv:
        argv[argv.index("--rows") + 1] = str(actual_base)
    st["argv"] = argv
    if "multi_gpu" in stage and stage["multi_gpu"].get("mode") == "row_range_merge":
        mg = dict(stage["multi_gpu"])
        wpp = mg.get("wave_plan_params")
        if not isinstance(wpp, dict):
            raise QuantizeError("hout row_range_merge plan missing wave_plan_params")
        rebuilt = _build_hout_waves_plan(
            work_dir=Path(wpp["work_dir"]), hout_dir=Path(wpp["hout_dir"]),
            model_dir=Path(wpp["model_dir"]), effective_text_dir=Path(wpp["effective_text_dir"]),
            gpus=list(wpp.get("all_gpus") or []), stage_device=str(wpp["stage_device"]),
            threads=int(wpp["threads"]), hout_row_chunk=str(wpp["hout_row_chunk"]),
            hout_rows=actual_base, n_est_rows=actual_base, n_apps=int(wpp["n_apps"]),
            seq_len=int(wpp["seq_len"]), hidden_size=int(wpp["hidden_size"]),
            hc_mult=int(wpp["hc_mult"]), is_looped=bool(wpp["is_looped"]),
            model_settings=wpp.get("model_settings"), has_history=bool(wpp.get("has_history", False)),
            carry_mult=wpp.get("carry_mult"), segment=int(wpp.get("segment", 1)),
            offload_argv=list(wpp.get("offload_argv") or ()),
            width_map=wpp.get("width_map"), segment_arg=wpp.get("segment_arg"),
            max_host_ram_bytes=wpp.get("max_host_ram_bytes"),
            max_layer_params=int(wpp.get("max_layer_params") or 0),
            is_moe=bool(wpp.get("is_moe", False)),
            offload_mode=str(wpp.get("offload_mode") or "auto"),
            max_gram_dim=int(wpp.get("max_gram_dim") or 0),
        )
        if rebuilt is None:
            st.pop("multi_gpu", None)
        else:
            old_ma = list(mg.get("merge_argv") or [])
            if "--merge" in old_ma:
                oend = old_ma.index("--merge") + 1
                while oend < len(old_ma) and not str(old_ma[oend]).startswith("-"):
                    oend += 1
                if oend < len(old_ma):
                    rebuilt["merge_argv"] = list(rebuilt["merge_argv"]) + old_ma[oend:]
            st["multi_gpu"] = rebuilt
    return st


def _run_parallel_shard_merge(stage: dict, *, extra_env: dict[str, str] | None = None, keep_work: bool = False,
                              deadline: float | None = None) -> int:
    """Run shard subprocesses in parallel (supporting sequential disk-bounded waves for ``hout``), then run merge."""
    return _orch_run_parallel_shard_merge(
        stage, extra_env=extra_env, keep_work=keep_work, error_cls=QuantizeError, deadline=deadline,
        run_stage_fn=_run_stage_subprocess, spawn_stage_fn=_spawn_stage_subprocess, terminate_procs_fn=_terminate_procs,
    )


def _hout_stage_with_segment(stage: dict, segment: str) -> dict:
    """The hout stage with ``--segment`` set to this run's --hout-segment, in its argv and every shard's (a saved
    hout plan from an earlier run keeps the old value otherwise). A hout that has already begun keeps the segment
    size it began with (its checkpoints are laid out per segment); delete its folder to restart it with another."""
    st = dict(stage, argv=_rewrite_flag(list(stage.get("argv") or ()), "--segment", segment))
    mg = st.get("multi_gpu")
    if isinstance(mg, dict) and mg.get("mode") == "row_range_merge":
        mg = dict(mg)
        waves = [[dict(sh, argv=_rewrite_flag(list(sh.get("argv") or ()), "--segment", segment)) for sh in ws]
                 for ws in (mg.get("waves") or [mg.get("shards") or []])]
        mg["waves"] = waves
        mg["shards"] = [sh for ws in waves for sh in ws]
        st["multi_gpu"] = mg
    return st


def _rewrite_flag(argv: list[str], flag: str, val: str) -> list[str]:
    """argv with ``flag val`` (replaced if present, else appended)."""
    av = list(argv)
    if flag in av and av.index(flag) + 1 < len(av):
        av[av.index(flag) + 1] = val
    else:
        av += [flag, val]
    return av


def _argv_with_budget(argv: list[str], flag: str, minutes: float) -> list[str]:
    """argv with `flag minutes` set (replaced if present): the time budget of --max-hours, given at run time only."""
    return _rewrite_flag(argv, flag, f"{max(minutes, 0.01):.2f}")


@contextmanager
def _work_dir_lock(work_dir: Path):
    """Hold an exclusive non-blocking POSIX ``flock`` on ``<work>/.quantize.lock``.

    Releases strictly by closing the descriptor (never ``LOCK_UN``) so child ``convert`` processes inheriting
    the descriptor via ``pass_fds`` keep the lock alive even if the parent process is killed. Yields the open
    fd on POSIX, or ``None`` when ``fcntl`` / filesystem locking is unavailable (callers must skip foreign-claim
    sweeps when ``None``). Assumes exclusive local ownership of ``work_dir`` (do not mix remote NFS workers).
    """
    try:
        import fcntl
    except ImportError:
        yield None
        return
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(work_dir / ".quantize.lock", os.O_CREAT | os.O_RDWR, 0o666)
    except OSError as e:
        raise QuantizeError(f"cannot lock work directory {work_dir}: {e}") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        if isinstance(e, BlockingIOError) or e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            raise QuantizeError(f"work directory {work_dir} is already in use by another live fitq quantize process") from None
        if e.errno in (errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS):
            yield None
            return
        raise QuantizeError(f"cannot lock work directory {work_dir}: {e}") from None
    try:
        yield fd
    finally:
        os.close(fd)


def _run_moe_lead_workers(
    stage: dict,
    plan_map_result_path: Path | None,
    *,
    init_timeout_s: float = 3600.0,
    extra_env: dict[str, str] | None = None,
    budget_min: float | None = None,
    pass_fds: tuple[int, ...] = (),
) -> int:
    """Run MoE lead (`--expert-workers --pipeline 2`) on gpus[0] + N-1 workers (`--worker`) on gpus[1:]."""
    mg, mod = stage["multi_gpu"], stage["module"]
    effort_auto = bool(stage.get("effort_auto", False))
    base_env = dict(extra_env) if extra_env else {}
    def _maybe_patch(av: list[str]) -> list[str]:
        av = (_patch_convert_argv_from_plan_map(av, plan_map_result_path, required=True, effort_auto=effort_auto)
              if plan_map_result_path is not None else list(av))
        return _argv_with_budget(av, "--budget-min", budget_min) if budget_min is not None else av
    lead_ready = Path(mg["work_dir"]) / "lead.ready"
    lead_proc = _spawn_stage_subprocess(
        mod, _maybe_patch(mg["lead"]["argv"]), extra_env={**base_env, **_gpu_env(mg["lead"]["gpu"])}, pass_fds=pass_fds,
    )
    worker_procs: list[subprocess.Popen] = []

    def _is_lead_ready() -> bool:
        try:
            return lead_ready.is_file() and int(json.loads(lead_ready.read_text(encoding="utf-8")).get("pid", -1)) == int(lead_proc.pid)
        except (OSError, ValueError, TypeError):
            return False

    try:
        t_start = time.monotonic()
        deadline, next_log = t_start + float(init_timeout_s), t_start + 60.0
        while not _is_lead_ready() and lead_proc.poll() is None and time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_log:
                print(f"[fitq quantize] waiting for convert lead startup (pid {lead_proc.pid}, {now - t_start:.0f}s elapsed; hashing checkpoint shards)...", flush=True)
                next_log = now + 60.0
            time.sleep(0.25)
        if lead_proc.poll() is not None:
            return int(lead_proc.returncode)
        if not _is_lead_ready():
            print(f"[fitq quantize] convert lead (pid {lead_proc.pid}) did not signal ready within {init_timeout_s:.0f}s; aborting", file=sys.stderr)
            _terminate_procs([lead_proc])
            return 1
        for wspec in mg["workers"]:
            worker_procs.append(
                _spawn_stage_subprocess(
                    mod, _maybe_patch(wspec["argv"]), extra_env={**base_env, **_gpu_env(wspec["gpu"])}, pass_fds=pass_fds,
                )
            )
        while lead_proc.poll() is None:
            for wp in worker_procs:
                wrc = wp.poll()
                if wrc is not None and wrc not in (0, 3):
                    print(f"[fitq quantize] convert worker exited with code {wrc}; stopping lead & workers", file=sys.stderr)
                    _terminate_procs([lead_proc, *worker_procs])
                    return int(wrc)
            time.sleep(0.5)
        lead_rc = int(lead_proc.returncode)
        _terminate_procs(worker_procs)
        return lead_rc
    except BaseException:
        _terminate_procs([lead_proc, *worker_procs])
        raise


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if getattr(a, "trust_remote_code", False):
        os.environ["FITQ_TRUST_REMOTE_CODE"] = "1"
    try:
        plan, auto_map_doc = _build_plan_with_automap(a)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    try:
        _preflight_checks(plan, a)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2
    work_dir, out_dir, gpus = Path(plan["work"]), Path(plan["out"]), list(plan.get("gpus") or [])
    cleanup_dir: Path | None = None
    try:
        with _work_dir_lock(work_dir) as lock_fd:
            state_path, state = _init_or_resume_state(plan)
            from fitq.convert.runtime.ux import format_preflight_summary, reap_stale_fitq_shm, shm_signal_guard
            reap_stale_fitq_shm()
            try:
                pf_info = automap.inspect_model(Path(plan["model"]), model_settings=getattr(a, "model_settings", None))
            except Exception:
                pf_info = {}
            print(
                format_preflight_summary(
                    plan,
                    info=pf_info,
                    smi_gpus=_query_nvidia_smi_gpus(),
                    expert_source=str(getattr(a, "expert_source", "auto") or "auto"),
                    offload_experts=str(getattr(a, "offload_experts", "auto") or "auto"),
                    pack_mode=str(getattr(a, "pack_mode", DEFAULT_PACK_MODE) or DEFAULT_PACK_MODE),
                    stream_wave_size=str(getattr(a, "stream_wave_size", "auto") or "auto"),
                    clean_shard=str(getattr(a, "clean_shard", "auto") or "auto"),
                ),
                flush=True,
            )
            has_plan_map = any(s["name"] == "plan_map" for s in plan["stages"])
            has_ingest = any(s["name"] == "ingest" for s in plan["stages"])
            if auto_map_doc is not None and "auto_width_map" in plan and not has_plan_map:
                automap.write_width_map(auto_map_doc, Path(plan["auto_width_map"]["path"]))

            stages, plan_map_result_path = plan["stages"], work_dir / "plan_map_result.json"
            ram_env = {"FITQ_MAX_HOST_RAM_BYTES": str(int(plan["max_host_ram_bytes"]))} if plan.get("max_host_ram_bytes") else {}
            single_gpu_env = {**ram_env, **(_gpu_env(gpus[0]) if gpus else {})}
            conv_pass_fds = (lock_fd,) if lock_fd is not None else ()

            def _fail_stage(sn: str, msg: str) -> int:
                state["stages"][sn] = {"state": StageState.FAILED.value, "rc": 2}
                _write_pipeline_state(state_path, state)
                print(f"fitq quantize: {msg}", file=sys.stderr)
                return 2

            t_budget0 = time.time()
            max_hours = getattr(a, "max_hours", None)

            def _budget_left_min() -> float | None:
                """Minutes left of --max-hours (None: no budget)."""
                return None if not max_hours else float(max_hours) * 60.0 - (time.time() - t_budget0) / 60.0

            with shm_signal_guard():
                for idx, stage in enumerate(stages):
                    sname = stage["name"]
                    if ((state.get("stages") or {}).get(sname) or {}).get("state") == StageState.DONE.value:
                        print(f"[fitq quantize] stage={sname} state=done (skipping)", flush=True)
                        continue
                    left = _budget_left_min()
                    if left is not None and left < 1.0:
                        state.setdefault("stages", {})[sname] = {"state": StageState.PAUSED.value, "rc": 3}
                        _write_pipeline_state(state_path, state)
                        print(f"[fitq quantize] --max-hours {max_hours} used up before stage {sname}: paused (exit 3); "
                              "rerun the same command to resume", file=sys.stderr)
                        return 3
                    state.setdefault("stages", {})[sname] = {"state": StageState.RUNNING.value, "rc": None}
                    _write_pipeline_state(state_path, state)
                    print(f"[fitq quantize] stage={sname} module={stage['module']}", flush=True)

                    if sname == "ingest":
                        rc = _run_ingest_stage(stage)
                    elif sname == "plan_map":
                        rc = _run_plan_map_stage(stage)
                    elif sname == "sensitivity" and "multi_gpu" in stage:
                        rc = _run_parallel_shard_merge(stage, extra_env=ram_env or None)
                    elif sname == "hout":
                        saved_hout = state.get("hout_exec_plan")
                        try:
                            if isinstance(saved_hout, dict) and saved_hout.get("name") == "hout":
                                eff_stage = saved_hout
                            else:
                                if stage.get("disk_error"):
                                    raise QuantizeError(str(stage["disk_error"]))
                                eff_stage = _patch_hout_rows_from_ingest(stage, work_dir / "calib") if has_ingest else stage
                                state["hout_exec_plan"] = eff_stage
                                _write_pipeline_state(state_path, state)
                            if a.hout_segment is not None:
                                eff_stage = _hout_stage_with_segment(eff_stage, str(a.hout_segment))
                            if "multi_gpu" in eff_stage:
                                rc = _run_parallel_shard_merge(
                                    eff_stage, extra_env={**ram_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                                    keep_work=bool(plan.get("keep_work", False)),
                                    deadline=None if left is None else time.time() + left * 60.0,
                                )
                            else:
                                h_argv = (_argv_with_budget(eff_stage["argv"], "--max-minutes", left) if left is not None
                                          else eff_stage["argv"])
                                rc = _run_stage_subprocess(eff_stage["module"], h_argv,
                                                           extra_env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8", **single_gpu_env})
                        except QuantizeError as e:
                            return _fail_stage(sname, str(e))
                    elif sname == "convert":
                        req_loop_b = int(stage.get("looped_scratch_bytes") or 0)
                        if req_loop_b > 0 and not (work_dir / "state.json").is_file():
                            free_b = _free_disk_bytes(work_dir)
                            if free_b is not None and req_loop_b > 0.95 * free_b:
                                return _fail_stage(
                                    sname,
                                    f"looped convert requires ~{req_loop_b / 1e9:.1f} GB scratch disk for work/loop + streams "
                                    f"under {work_dir}, but only {free_b / 1e9:.1f} GB is free. "
                                    f"Point --work to a larger filesystem or reduce --calib-rows.",
                                )
                        if lock_fd is not None:
                            from fitq.convert.runtime.workers import clear_foreign_claims
                            cleared = clear_foreign_claims(work_dir)
                            if cleared:
                                hosts = ", ".join(sorted({h for _, h in cleared}))
                                print(
                                    f"[fitq quantize] cleared {len(cleared)} orphaned claim(s) from prior container/host ({hosts})",
                                    flush=True,
                                )
                        try:
                            mg = stage.get("multi_gpu")
                            if mg and mg["mode"] in ("moe_lead_workers", "dense_lead_workers", "looped_moe_lead_workers"):
                                rc = _run_moe_lead_workers(
                                    stage, plan_map_result_path if has_plan_map else None,
                                    extra_env=ram_env or None, budget_min=left, pass_fds=conv_pass_fds,
                                )
                            else:
                                if mg:
                                    kind_lbl = "looped model" if mg["mode"] == "looped_single_gpu" else "dense model"
                                    print(f"[fitq quantize] {kind_lbl}: running convert on GPU {mg['gpus'][0]} "
                                          f"(H_out & sensitivity used all {len(mg['all_gpus'])} GPUs)", flush=True)
                                stage_argv = (
                                    _patch_convert_argv_from_plan_map(stage["argv"], plan_map_result_path, required=True,
                                                                      effort_auto=bool(stage.get("effort_auto", False)))
                                    if has_plan_map else stage["argv"]
                                )
                                env_c = ({**ram_env, **_gpu_env(mg["gpus"][0])} if mg else (dict(single_gpu_env) or None))
                                if left is not None:
                                    stage_argv = _argv_with_budget(stage_argv, "--budget-min", left)
                                rc = _run_stage_subprocess(
                                    stage["module"], stage_argv, extra_env=env_c, pass_fds=conv_pass_fds,
                                )
                        except QuantizeError as e:
                            return _fail_stage(sname, str(e))
                    else:
                        rc = _run_stage_subprocess(stage["module"], stage["argv"],
                                                   extra_env=(dict(single_gpu_env) or None) if sname == "sensitivity" else (ram_env or None))

                    if rc == 0:
                        state["stages"][sname] = {"state": StageState.DONE.value, "rc": 0}
                        if state_path.parent.exists() or idx + 1 < len(stages):
                            _write_pipeline_state(state_path, state)
                    elif rc == 3:
                        state["stages"][sname] = {"state": StageState.PAUSED.value, "rc": 3}
                        _write_pipeline_state(state_path, state)
                        print(f"[fitq quantize] stage {sname} paused (resumable, exit 3)", file=sys.stderr)
                        return 3
                    else:
                        state["stages"][sname] = {"state": StageState.FAILED.value, "rc": int(rc)}
                        _write_pipeline_state(state_path, state)
                        print(f"[fitq quantize] stage {sname} exited with code {rc}", file=sys.stderr)
                        return rc

            if not plan.get("keep_work", False) and work_dir.is_dir():
                protected_inputs: list[Path | str] = [plan["model"]]
                for raw_t in (a.text or ()):
                    for _cat, src in text_ingest.parse_text_specs(raw_t):
                        if not text_ingest.is_hf_dataset_spec(src):
                            protected_inputs.append(src)
                protected_inputs.extend(p for p in (a.hout, a.sensitivity, a.width_map) if p)
                if a.coverage and a.coverage not in ("none", "auto") and Path(a.coverage).exists():
                    protected_inputs.append(a.coverage)
                if a.model_settings and Path(a.model_settings).exists():
                    protected_inputs.append(a.model_settings)
                if _is_safe_work_dir_to_delete(work_dir, out_dir, protected_paths=protected_inputs):
                    resolved_work = work_dir.resolve()
                    trash_dir = resolved_work.with_name(f".{resolved_work.name}.cleanup.{os.getpid()}.{time.time_ns()}")
                    try:
                        resolved_work.rename(trash_dir)
                        cleanup_dir = trash_dir
                    except OSError as e:
                        print(
                            f"[fitq quantize] warning: could not stage {work_dir} for cleanup ({e}); retaining work dir",
                            file=sys.stderr,
                        )
                else:
                    print(f"[fitq quantize] warning: skipping work dir cleanup because --out or an input path overlaps or lies inside --work ({work_dir})", file=sys.stderr)
    except QuantizeError as e:
        print(f"fitq quantize: {e}", file=sys.stderr)
        return 2

    if cleanup_dir is not None:
        shutil.rmtree(cleanup_dir)
        print(f"[fitq quantize] cleaned up verified work dir {work_dir} (pass --keep-work to retain)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
