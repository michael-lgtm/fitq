# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Header-only FITQ quantization planner (``fitq plan``).

Inspects ONLY ``config.json`` and ``*.safetensors`` headers (zero weight bytes loaded, zero GPU needed)
and prints a plain-English sizing, VRAM, KV cache, width-breakdown, TP-compatibility, and conversion-resource plan.

Examples:
    fitq plan --model /path/to/model --vram 24GB --context 32k --users 1
    fitq plan --model /path/to/model --vram 64GiB --cards 2 --context 128k --users 8 --kv-dtype q8
    fitq plan --model /path/to/model --target-gb 18.6 --context 128k --users 1
    fitq plan --model /path/to/model --bpw 4.0 --prefer-speed --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fitq.budget import automap
from fitq.budget import memory as mem
from fitq.budget.solver import (
    DEFAULT_PROBE_PAIR,
    DEFAULT_SENSITIVITY_MODE,
    PROBE_PAIRS,
    SENSITIVITY_MODES,
    build_automap_kwargs,
    enforce_prefer_speed_moe,
    validate_targeting_opts,
)
from fitq.format.codes import parse_bits
from fitq.format.hadamard import DEFAULT_SHARDED_ROT_IN_MAX, validate_rot_in_sharded_max, validate_tp_safe


class PlanError(ValueError):
    """Hard refusal for invalid ``fitq plan`` arguments or impossible targets."""


def _bits_arg(raw: str) -> int | float:
    try:
        return parse_bits(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _positive_int_arg(raw: str) -> int:
    try:
        v = int(raw)
        return validate_tp_safe(v)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_targeting_arguments(
    p: argparse.ArgumentParser,
    *,
    hw_group: argparse._ArgumentGroup | None = None,
    opt_group: argparse._ArgumentGroup | None = None,
    adv_group: argparse._ArgumentGroup | None = None,
) -> None:
    """Attach hardware-neutral memory, KV, vision/MTP, TP, and allocation flags shared by ``plan`` and ``quantize``."""
    g_hw = hw_group if hw_group is not None else p.add_argument_group("Target Serving Hardware / Size")
    g_opt = opt_group if opt_group is not None else p.add_argument_group("Options")
    g_adv = adv_group if adv_group is not None else p.add_argument_group("Advanced")

    g_hw.add_argument("--vram", default=None, metavar="SIZE",
                      help="Target GPU VRAM per card (scalar e.g. 24GB, 64GiB, or comma-separated per-card PP list e.g. 32G,24G or 96G,64G,64G,64G,64G)")
    g_hw.add_argument("--cards", type=_positive_int_arg, default=None, metavar="N",
                      help="Number of GPUs to serve on / TP ranks (default: 1, or inferred from comma-separated --vram)")
    g_hw.add_argument("--parallel", choices=["tp", "pp"], default=None,
                      help="Multi-GPU parallelism mode: tp (tensor parallel, default for scalar --vram) or pp (pipeline parallel, auto-selected for comma-separated --vram)")
    g_hw.add_argument("--context", default=None, metavar="TOKENS",
                      help="Context length per user (e.g. 32k, 128k, 1M; required with --vram in 'fitq quantize', optional preview menu in 'fitq plan')")
    g_hw.add_argument("--users", type=_positive_int_arg, default=1, metavar="U",
                      help="Concurrent users / sequences (default: 1)")
    g_hw.add_argument("--kv-dtype", choices=["bf16", "q8"], default="bf16",
                      help="KV cache dtype: bf16 (default) or q8")
    g_hw.add_argument("--target-gb", type=float, default=None,
                      help="Target on-disk size in GB (1e9 bytes; mixed-width FITQ auto-allocation)")
    g_hw.add_argument("--bpw", type=float, default=None,
                      help="Target average bits per weight (2.0..8.0; mixed-width FITQ auto-allocation)")

    g_opt.add_argument("--quality", choices=["fast", "standard", "max"], default=None,
                       help="Calibration quality tier: max (default — two-sided Hessians + asymmetric 2x search effort "
                            "(t2=2048, t2p5=1024, t3=512 constrained, t3p5..t6=1024 dense / 512 routed) + "
                            "fast 32-row KL sensitivity & auto-scaled clean MoE routing pass; resolves cleanly to "
                            "fixed-width two-sided + 2x effort with --bits/--width-map), "
                            "standard (two-sided Hessians, 1x effort, no sensitivity scan), "
                            "fast (one-sided H_in only, 1x effort)")
    g_opt.add_argument("--prefer-speed", action="store_true",
                       help="MoE only: cap always-read non-expert layers at t6 with mild active-read weight (refused on dense)")

    g_adv.add_argument("--bits", type=_bits_arg, default=None, metavar="{2,2.5,3,3.5,4,5,6}",
                       help="Uniform FITQ trellis bit-width (2, 2.5, 3, 3.5, 4, 5, 6)")
    g_adv.add_argument("--reserve", default="2.0GiB", metavar="SIZE",
                       help="Per-card safety reserve; raise to leave extra VRAM for on-GPU prompt/prefix caches (default: 2.0GiB)")
    g_adv.add_argument("--drafter", default="none", metavar="none|plain8|t6|bf16|SIZE",
                       help="Optional speculative drafter VRAM footprint: none (default), plain8 (default drafter format), t6, bf16, or explicit size (e.g. 1.2GiB)")
    g_adv.add_argument("--include-vision-vram", action="store_true",
                       help="Count vision-tower weights inside GPU VRAM budget (default: text-only GPU VRAM)")
    g_adv.add_argument("--vision", choices=list(automap.VALID_VISION), default="int8",
                       help="Vision-tower weights on VLMs: omit | int8 (default, int8row) | exact")
    g_adv.add_argument("--mtp", choices=list(automap.VALID_MTP), default="keep",
                       help="Built-in MTP drafting block: keep (default, packed4) | omit")
    g_adv.add_argument("--embedding", choices=list(automap.VALID_EMBEDDING), default="int8row",
                       help="Token embedding storage: int8row (default, per-row int8) | exact (as shipped)")
    g_adv.add_argument("--table", choices=list(automap.VALID_TABLE), default=automap.rules.TABLE_DEFAULT,
                       help="Host-side lookup table storage (e.g. PLE n-gram tables): int8row (default, recommended for quality) | t4 | t6 | exact")
    g_adv.add_argument("--single-node", action="store_true",
                       help="Opt-in wide input Hadamard blocks on row-parallel inputs (o_proj, out_proj, down_proj, down) "
                            "for 1-2 node deployments (default caps cut inputs at 128 for out-of-the-box multi-node TP)")
    g_adv.add_argument("--tp-safe", type=_positive_int_arg, default=1, metavar="N",
                       help="Cap TP-cut input and output Hadamard blocks so TP=N shards never cross a Hadamard block "
                            "boundary (e.g. --tp-safe 4 for 2304-wide experts where 2304/4=576; default: 1)")
    g_adv.add_argument("--sensitivity", default=None, metavar="DIR",
                       help="Measured sensitivity KL damage table file or directory (auto-enables sensitivity allocation)")
    g_adv.add_argument("--sensitivity-mode", choices=list(SENSITIVITY_MODES), default=DEFAULT_SENSITIVITY_MODE,
                       help="Sensitivity probe mode for --quality max: 2pt-fp32 (default) or 1pt-legacy")
    g_adv.add_argument("--probe-pair", choices=list(PROBE_PAIRS), default=DEFAULT_PROBE_PAIR,
                       help=f"2-point low+high probe pair for 2pt-fp32 sensitivity (default: {DEFAULT_PROBE_PAIR})")
    g_adv.add_argument("--model-settings", default=None, metavar="FILE",
                       help="Optional explicit model settings JSON path")
    g_adv.add_argument("--role-widths", action="append", default=None, metavar="ROLE=W1,W2",
                       help="Restrict allowed Option-2 widths for a role (repeatable, e.g. --role-widths experts=4,t6 "
                            "--role-widths attn=8; roles: experts, mlp, attn, linear_attn, shared, lm_head)")
    # Hidden backward-compatible flag (inferred automatically from --quality max / --sensitivity)
    p.add_argument("--alloc", choices=list(automap.VALID_ALLOC), default=None, help=argparse.SUPPRESS)


def parse_targeting_options(a: argparse.Namespace) -> dict:
    """Parse and validate shared targeting options into normalized numeric values."""
    context_explicit = a.context is not None
    vram_per_card: list[float] | None = None
    try:
        if a.vram is not None:
            vram_list = mem.parse_vram_spec(a.vram)
            if len(vram_list) > 1:
                vram_per_card = vram_list
                vram_gib = float(sum(vram_list) / len(vram_list))
            else:
                vram_gib = float(vram_list[0])
        else:
            vram_gib = None
        reserve_gib = mem.parse_vram_gib(a.reserve)
        context_tokens = mem.parse_context(a.context) if context_explicit else 4096
        mem.drafter_footprint_gib(a.drafter)
        role_widths = automap.rules.parse_role_widths(getattr(a, "role_widths", None))
    except ValueError as e:
        raise PlanError(str(e)) from None

    cards_raw = getattr(a, "cards", None)
    if vram_per_card is not None:
        if cards_raw is not None and int(cards_raw) != len(vram_per_card):
            raise PlanError(
                f"--cards {cards_raw} does not match {len(vram_per_card)} entries in --vram {a.vram!r}"
            )
        cards = len(vram_per_card)
    else:
        cards = int(cards_raw) if cards_raw is not None else 1

    raw_par = getattr(a, "parallel", None)
    if raw_par is None:
        parallel = "pp" if (vram_per_card is not None and len(vram_per_card) > 1) else "tp"
    else:
        parallel = str(raw_par).strip().lower()
    if parallel == "tp" and mem.is_asymmetric_vram(vram_per_card):
        raise PlanError(
            f"asymmetric --vram {a.vram!r} requires --parallel pp "
            "(cannot use --parallel tp with heterogeneous card VRAM capacities)"
        )
    if parallel == "pp" and vram_per_card is None and vram_gib is not None:
        vram_per_card = [float(vram_gib)] * cards

    users = int(a.users)
    single_node = bool(getattr(a, "single_node", False))
    rot_in_sharded_max = None if single_node else DEFAULT_SHARDED_ROT_IN_MAX
    tp_safe = validate_tp_safe(int(getattr(a, "tp_safe", 1) or 1))
    quality_explicit = a.quality is not None
    eff_quality = str(a.quality) if quality_explicit else "max"

    if a.alloc is not None:
        eff_alloc = a.alloc
        if eff_quality == "max" and a.sensitivity is not None:
            eff_alloc = "sensitivity"
    elif a.sensitivity is not None:
        eff_alloc = "sensitivity"
    else:
        eff_alloc = "fast"

    return {
        "vram_gib": vram_gib,
        "vram_per_card": vram_per_card,
        "parallel": parallel,
        "cards": cards,
        "context_tokens": context_tokens,
        "context_explicit": context_explicit,
        "users": users,
        "kv_dtype": a.kv_dtype,
        "reserve_gib": reserve_gib,
        "drafter": a.drafter,
        "include_vision_vram": bool(a.include_vision_vram),
        "target_gb": a.target_gb,
        "bpw": a.bpw,
        "bits": a.bits,
        "prefer_speed": bool(a.prefer_speed),
        "vision": a.vision,
        "mtp": a.mtp,
        "embedding": str(getattr(a, "embedding", "int8row") or "int8row"),
        "table": str(getattr(a, "table", automap.rules.TABLE_DEFAULT) or automap.rules.TABLE_DEFAULT),
        "tp_safe": tp_safe,
        "rot_in_sharded_max": rot_in_sharded_max,
        "single_node": single_node,
        "alloc": eff_alloc,
        "sensitivity": a.sensitivity,
        "sensitivity_mode": str(getattr(a, "sensitivity_mode", DEFAULT_SENSITIVITY_MODE) or DEFAULT_SENSITIVITY_MODE),
        "probe_pair": str(getattr(a, "probe_pair", DEFAULT_PROBE_PAIR) or DEFAULT_PROBE_PAIR),
        "quality": eff_quality,
        "quality_explicit": quality_explicit,
        "model_settings": a.model_settings,
        "allow_lowbit": bool(getattr(a, "allow_lowbit", False)),
        "role_widths": {k: list(v) for k, v in sorted(role_widths.items())} if role_widths else None,
    }


DEFAULT_CONTEXT_MENU: tuple[int, ...] = (32768, 65536, 131072, 262144)


def _validate_plan_inputs(model_path: Path, opts: dict) -> None:
    """Validate model-wide inputs and flag exclusivity before running single-plan or context-menu sizing."""
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise PlanError(f"--model {model_path}: directory with config.json not found")
    validate_targeting_opts(opts, check_sensitivity_exists=True, error_cls=PlanError)


def compute_context_menu(model_dir: Path | str, opts: dict, contexts: tuple[int, ...] = DEFAULT_CONTEXT_MENU) -> dict:
    """Compute a multi-context tradeoff menu when ``fitq plan --vram`` is run without ``--context``."""
    model_path = Path(model_dir)
    _validate_plan_inputs(model_path, opts)
    try:
        info = automap.inspect_model(model_path, model_settings=opts["model_settings"])
    except (automap.AutoMapError, ValueError, OSError) as e:
        raise PlanError(str(e)) from None
    enforce_prefer_speed_moe(bool(opts.get("prefer_speed")), bool(info.get("is_moe")), error_cls=PlanError)
    if opts.get("sensitivity") is not None:
        try:
            automap._load_sensitivity_costs(
                Path(opts["sensitivity"]),
                info["units"],
                head_unit=info.get("lm_head_unit"),
                st=info.get("settings"),
            )
        except (automap.AutoMapError, ValueError, OSError) as e:
            raise PlanError(str(e)) from None
    rows: list[dict] = []
    for ctx in contexts:
        sub_opts = {**opts, "context_tokens": int(ctx), "context_explicit": True}
        try:
            p = compute_plan(model_path, sub_opts)
            s = p["summary"]
            sv = s["serving_vram"]
            fits_flag = bool(sv.get("fits", True))
            if not fits_flag:
                rows.append({
                    "context": int(ctx),
                    "fits": False,
                    "reason": (
                        f"total {sv['total_per_card_gib']:.2f} GiB/card exceeds --vram {opts['vram_gib']:g} GiB/card"
                    ),
                    "disk_gb": s["disk_gb"],
                    "weights_per_card_gib": sv["weights_per_card_gib"],
                    "kv_gib_per_card": sv["kv_gib_per_card"],
                    "state_gib_per_card": sv["state_gib_per_card"],
                    "total_per_card_gib": sv["total_per_card_gib"],
                })
            else:
                rows.append({
                    "context": int(ctx),
                    "fits": True,
                    "disk_gb": s["disk_gb"],
                    "text_gpu_vram_gib": s["text_gpu_vram_gib"],
                    "weights_per_card_gib": sv["weights_per_card_gib"],
                    "kv_gib_per_card": sv["kv_gib_per_card"],
                    "state_gib_per_card": sv["state_gib_per_card"],
                    "total_per_card_gib": sv["total_per_card_gib"],
                    "predicted_bpw": s["predicted_bpw"],
                    "code_shares": s["code_shares"],
                    "needs_lowbit": s["needs_lowbit"],
                })
        except PlanError as e:
            rows.append({"context": int(ctx), "fits": False, "reason": str(e)})
    return {
        "format": "fitq-plan-menu/1",
        "model": str(model_path),
        "vram_gib": opts["vram_gib"],
        "vram_per_card": opts.get("vram_per_card"),
        "parallel": opts.get("parallel", "tp"),
        "cards": opts["cards"],
        "users": opts["users"],
        "kv_dtype": opts["kv_dtype"],
        "reserve_gib": opts["reserve_gib"],
        "rows": rows,
    }


def format_context_menu(menu: dict) -> str:
    """Render a plain-English multi-context tradeoff table for ``fitq plan --vram`` without ``--context``."""
    v_cards = menu.get("vram_per_card")
    if v_cards and menu.get("parallel") == "pp":
        v_desc = f"--vram {','.join(f'{v:g}' for v in v_cards)} GiB (PP, {menu['cards']} card(s))"
    else:
        v_desc = f"--vram {menu['vram_gib']:g} GiB x {menu['cards']} card(s)"
    lines = [
        f"FITQ Context Tradeoff Menu ({v_desc}, "
        f"users={menu['users']}, kv={menu['kv_dtype']}, reserve={menu['reserve_gib']:g} GiB)",
        "=" * 84,
        f"  {'Context':>8s} | {'Disk GB':>8s} | {'Weights/GPU':>11s} | {'KV+State/GPU':>12s} | {'Trunk bpw':>9s} | Notes",
        "-" * 84,
    ]
    for r in menu["rows"]:
        ctx_lbl = f"{r['context'] // 1024}K" if r["context"] % 1024 == 0 else str(r["context"])
        if r["fits"]:
            kv_st = r["kv_gib_per_card"] + r["state_gib_per_card"]
            note = "needs --allow-lowbit (<3b)" if r.get("needs_lowbit") else "fits cleanly"
            lines.append(
                f"  {ctx_lbl:>8s} | {r['disk_gb']:8.2f} | {r['weights_per_card_gib']:8.2f} GiB | "
                f"{kv_st:9.2f} GiB | {r['predicted_bpw']:9.2f} | {note}"
            )
        else:
            lines.append(f"  {ctx_lbl:>8s} | {'—':>8s} | {'—':>11s} | {'—':>12s} | {'—':>9s} | does not fit")
    lines += [
        "=" * 84,
        "Pick a context length and pass --context <TOKENS> (e.g. --context 128k) to lock a plan or run 'fitq quantize'.",
    ]
    return "\n".join(lines)


def compute_plan(model_dir: Path | str, opts: dict) -> dict:
    """Compute a complete header-only plan dict (width_map + memory/VRAM/TP/conversion summary)."""
    model_path = Path(model_dir)
    _validate_plan_inputs(model_path, opts)
    spec_count = sum(opts.get(k) is not None for k in ("vram_gib", "target_gb", "bpw", "bits"))

    bpw = 4.0 if spec_count == 0 else opts["bpw"]
    try:
        gen = automap.generate(
            model_path,
            **build_automap_kwargs(opts, bpw=bpw, uniform_bits=opts["bits"]),
        )
    except (automap.AutoMapError, ValueError) as e:
        raise PlanError(str(e)) from None

    return {
        "format": "fitq-plan/1",
        "model": str(model_path),
        "uniform_bits": opts["bits"],
        "quality": opts["quality"],
        "sensitivity_mode": opts["sensitivity_mode"],
        "probe_pair": opts["probe_pair"],
        "summary": gen["summary"],
        "width_map": gen["width_map"],
    }


def format_plan_table(plan: dict) -> str:
    """Render a crisp, plain-English human-readable plan table."""
    s = plan["summary"]
    sv = s["serving_vram"]
    ce = s["conversion_resources"]

    arch_kind = "MoE" if s["is_moe"] else "Dense"
    vis_note = (
        f"includes {s['vision_disk_gb']:.2f} GB vision ({s['vision_mode']})"
        if s["has_vision"] and s["vision_mode"] != "omit"
        else ("vision omitted" if s["has_vision"] else "text-only model")
    )
    kv_layout = "replicated per card (MLA)" if sv["kv_replicated"] else (
        f"sharded across {sv['cards']} cards" if sv["cards"] > 1 else "single card"
    )
    tp_str = ", ".join(f"TP={n}" for n in s["native_tp"])
    codes_str = ", ".join(f"{k} {v * 100:.1f}%" for k, v in s["code_shares"].items())

    lines = [
        f"FITQ Quantization Plan ({arch_kind}, {s['n_layers']} layers, {s['total_params'] / 1e9:.2f}B params)",
        "=" * 74,
        f"  {'On-disk size (calculated):':30s} {s['disk_gb']:7.2f} GB  ({vis_note})",
        f"  {'Average width (trunk):':30s} {s['predicted_bpw']:7.2f} bpw  (total {s['predicted_total_bpw']:.2f} bpw)",
        f"  {'Width breakdown:':30s} {codes_str}",
        f"  {'Allocator / quality:':30s} {s['alloc']} ({s['allocation_source']}) / {plan['quality']}"
        + (" / prefer-speed" if s["prefer_speed"] else ""),
        "-" * 74,
        f"  Serving GPU VRAM estimate (per card, {sv['cards']} card(s), prompt_rows={sv['prompt_rows']}):",
        (
            f"  {'  GPU weights:':30s} {sv['weights_per_card_gib']:7.2f} GiB  (total text+vision weights {sv['weights_total_gib']:.2f} GiB)"
            if (sv.get("include_vision_vram") and sv.get("vision_vram_gib", 0.0) > 0.0)
            else f"  {'  Text GPU weights:':30s} {sv['weights_per_card_gib']:7.2f} GiB  (total text weights {s['text_gpu_vram_gib']:.2f} GiB)"
        ),
        f"  {'  KV cache (' + sv['kv_dtype'] + '):':30s} {sv['kv_gib_per_card']:7.2f} GiB  ({kv_layout})",
        f"  {'  Per-user fixed state:':30s} {sv['state_gib_per_card']:7.2f} GiB",
        f"  {'  Drafter footprint:':30s} {sv['drafter_gib_per_card']:7.2f} GiB",
        f"  {'  Runtime + prompt scratch:':30s} {sv['runtime_scratch_gib']:7.2f} GiB",
        f"  {'  Safety reserve:':30s} {sv['reserve_gib']:7.2f} GiB",
        f"  {'  Total VRAM per card:':30s} {sv['total_per_card_gib']:7.2f} GiB  (active usage {sv['used_per_card_gib']:.2f} GiB)",
    ]
    if s.get("parallel") == "pp" and s.get("pp_stages"):
        pp_st = s["pp_stages"]
        lines.extend([
            "-" * 74,
            f"  Pipeline-Parallel (PP) Stage Plan ({len(pp_st)} card(s), peak util {sv.get('peak_utilization', 0.0) * 100:.1f}%):",
            f"  {'Stage':>5s} | {'VRAM':>7s} | {'Layers':>12s} | {'Weights':>8s} | {'KV+St':>7s} | {'Total':>8s} | {'Free':>7s}",
            "  " + "-" * 70,
        ])
        for st_r in pp_st:
            lr = st_r["layer_range"]
            lr_s = f"{lr[0]}..{lr[1]} ({st_r['layers']})" if lr is not None else "0 (0)"
            kv_st_s = float(st_r["kv_gib"]) + float(st_r["state_gib"])
            lines.append(
                f"  {st_r['stage']:5d} | {st_r['vram_gib']:5.1f}Gi | {lr_s:>12s} | "
                f"{st_r['weights_gib']:6.2f}Gi | {kv_st_s:5.2f}Gi | {st_r['total_gib']:6.2f}Gi | {st_r['headroom_gib']:5.2f}Gi"
            )
        lines.append(f"  VLLM_PP_LAYER_PARTITION={s['vllm_pp_layer_partition']}")
    tp_mode = "--single-node (uncapped)" if s.get("rot_in_sharded_max") is None else f"default multi-node (cut rot_in<={s['rot_in_sharded_max']})"
    if int(s.get("tp_safe", 1) or 1) > 1:
        tp_mode = f"{tp_mode}, --tp-safe {int(s['tp_safe'])}"
    lines.extend([
        "-" * 74,
        f"  {'Native TP compatibility:':30s} {tp_str}  ({tp_mode})",
        f"  {'Active read / token (1u / 8u):':30s} {s['active_read_gb_1u']:.2f} GB / {s['active_read_gb_8u']:.2f} GB",
        "-" * 74,
        "  Estimated conversion-time resources (calculated):",
        f"  {'  Host RAM:':30s} ~{ce['estimated_host_ram_gib']:.1f} GiB",
        f"  {'  Peak GPU VRAM:':30s} ~{ce['estimated_gpu_vram_gib']:.1f} GiB  (auto row-chunk={ce['recommended_row_chunk']}, segment={ce['recommended_segment']})",
        f"  {'  Transient scratch disk:':30s} ~{ce['estimated_scratch_disk_gb']:.1f} GB",
        "=" * 74,
    ])
    return "\n".join(lines)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fitq plan",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g_model = p.add_argument_group("Model")
    g_model.add_argument("--model", required=True, help="HuggingFace model directory (config.json + safetensors)")
    g_hw = p.add_argument_group("Target Serving Hardware / Size")
    g_opt = p.add_argument_group("Options")
    g_adv = p.add_argument_group("Advanced")
    add_targeting_arguments(p, hw_group=g_hw, opt_group=g_opt, adv_group=g_adv)
    g_adv.add_argument("--allow-lowbit", action="store_true", help="Allow >1B weights at 2/2.5-bit")
    g_opt.add_argument("--write-map", default=None, metavar="FILE", help="Optional path to write the planned qf-widthmap/1 JSON")
    g_opt.add_argument("--json", action="store_true", dest="as_json", help="Emit full plan as JSON")
    return p


def _fetch_hf_headers_only(repo_id: str) -> Path:
    """Fetch ONLY config.json + safetensors header metadata for a Hugging Face Hub repo (zero weight shards)."""
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    except ImportError as e:
        raise PlanError(
            f"--model {repo_id!r}: local directory not found and huggingface_hub is not installed "
            f"(pip install huggingface_hub or pass a local model directory)"
        ) from e

    # Fast path: if the full checkpoint is already cached locally, use it with zero network I/O
    try:
        cached = snapshot_download(repo_id=repo_id, local_files_only=True)
        cp = Path(cached)
        idx_p = cp / "model.safetensors.index.json"
        if idx_p.is_file():
            wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
            shard_names = set(wmap.values())
            has_shards = bool(shard_names) and all((cp / s).is_file() for s in shard_names)
        else:
            has_shards = any(cp.glob("*.safetensors"))
        if (cp / "config.json").is_file() and has_shards:
            return cp
    except Exception:
        pass

    cache_root = Path(os.environ.get("FITQ_CACHE_DIR") or (Path.home() / ".cache" / "fitq")) / "hub_headers"
    safe_name = repo_id.replace("/", "__")
    out_dir = cache_root / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[fitq] fetching headers only for Hugging Face model {repo_id!r}...", file=sys.stderr, flush=True)
    try:
        api = HfApi()
        sf_meta = api.get_safetensors_metadata(repo_id=repo_id)
        tensors: dict[str, dict] = {}
        files_meta = getattr(sf_meta, "files_metadata", None) or {}
        for _fname, fmeta in files_meta.items():
            tmap = getattr(fmeta, "tensors", None) or {}
            for tname, tinfo in tmap.items():
                shape = [int(d) for d in (getattr(tinfo, "shape", None) or [])]
                dtype = str(getattr(tinfo, "dtype", None) or "BF16")
                tensors[str(tname)] = {"shape": shape, "dtype": dtype}
        if not tensors:
            raise ValueError("safetensors metadata returned 0 tensors")

        from fitq.convert.runtime.atomic import atomic_write_bytes, atomic_write_json

        cfg_src = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
        atomic_write_bytes(out_dir / "config.json", cfg_src.read_bytes())
        for opt_name in ("hf_quant_config.json", "quantize_config.json", "tokenizer_config.json"):
            try:
                opt_src = Path(hf_hub_download(repo_id=repo_id, filename=opt_name))
                atomic_write_bytes(out_dir / opt_name, opt_src.read_bytes())
            except Exception:
                pass
        atomic_write_json(
            out_dir / ".fitq_safetensors_headers.json",
            {"repo_id": repo_id, "tensors": tensors},
            sort_keys=True,
        )
        return out_dir
    except Exception as e:
        raise PlanError(
            f"--model {repo_id!r}: failed to fetch headers-only metadata from Hugging Face Hub ({e})"
        ) from None


def resolve_model_dir(spec: str | Path, *, headers_only: bool = False) -> Path:
    """Resolve a local model directory OR a Hugging Face Hub repo ID (``org/model``) to a local directory.

    When ``headers_only=True`` (used by ``fitq plan``), fetches ONLY ``config.json`` and safetensors tensor
    metadata without downloading multi-GB weight shards.
    """
    raw = str(spec).strip()
    p = Path(raw).expanduser()
    if p.is_dir():
        return p
    # Check if spec looks like a Hugging Face Hub repo ID (org/repo, no leading path prefix)
    if (
        "/" in raw
        and raw.count("/") == 1
        and not raw.startswith(("/", ".", "~"))
        and all(part and not part.startswith(".") for part in raw.split("/"))
    ):
        if headers_only:
            return _fetch_hf_headers_only(raw)
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise PlanError(
                f"--model {raw!r}: local directory not found and huggingface_hub is not installed "
                f"(pip install huggingface_hub or pass a local model directory)"
            ) from e
        try:
            print(f"[fitq] resolving Hugging Face model {raw!r}...", file=sys.stderr, flush=True)
            local = snapshot_download(repo_id=raw)
            return Path(local)
        except Exception as e:
            raise PlanError(f"--model {raw!r}: failed to download from Hugging Face Hub: {e}") from None
    return p


def _linear_attention_advisory(model_dir: Path, model_settings: str | None) -> str | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    st = None
    try:
        from fitq.convert.settings import for_model
        st = for_model(model_dir, model_settings)
    except Exception:
        pass
    return mem.linear_attention_dependency_warning(st, cfg)


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        model_dir = resolve_model_dir(a.model, headers_only=True)
        opts = parse_targeting_options(a)
        _validate_plan_inputs(model_dir, opts)
        if opts["vram_gib"] is not None and not opts["context_explicit"]:
            if a.write_map:
                raise PlanError("--write-map with --vram requires an explicit --context (e.g. --context 128k)")
            menu = compute_context_menu(model_dir, opts)
            if a.as_json:
                print(json.dumps(menu, indent=2))
            else:
                print(format_context_menu(menu))
            if (la_warn := _linear_attention_advisory(model_dir, opts["model_settings"])):
                print(f"[fitq plan] {la_warn}", file=sys.stderr, flush=True)
            return 0
        plan = compute_plan(model_dir, opts)
        if a.write_map:
            automap.write_width_map(plan["width_map"], Path(a.write_map))
    except (PlanError, OSError) as e:
        print(f"fitq plan: {e}", file=sys.stderr)
        return 2
    if a.as_json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_plan_table(plan))
    if (la_warn := _linear_attention_advisory(model_dir, opts["model_settings"])):
        print(f"[fitq plan] {la_warn}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
