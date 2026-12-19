# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CLI parser, recipe defaults, option validation, and choice helpers for ``fitq.convert.driver``."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

from fitq import __version__ as fitq_version
from fitq.convert.runtime.compat import set_ieee_fp32
from fitq.format.codes import canonical_value
from fitq.format.hadamard import DEFAULT_SHARDED_ROT_IN_MAX, validate_rot_in_sharded_max


# ----------------------------------------------------------------------------------------------------------------------
# options
# ----------------------------------------------------------------------------------------------------------------------
DEFAULTS = dict(effort=None, end=None, kernel="auto", seed=0, damp=0.01, damp_out=1.0, lazy=128, calib_bs=8,
                calib_n=None, moe_cover_cap=2.0, moe_cover_n=None, moe_eps=0.01, rot_in_max=None,
                rot_in_sharded_max=DEFAULT_SHARDED_ROT_IN_MAX, rot_out_max=128,
                rounding="twosided", onesided=None, attn="packed", sign_groups="pinned", hout_seed=0,
                hout_labels=1, vision="exact", moe_dense="onesided", mtp="packed4", head="plain8", table="exact",
                head_chunk=8192, expert_chunk=16, tap_chunk=64)
CODE_OPTS = ("mtp", "head", "table", "embedding")   # options whose value may be CODE[:EFFORT]: recorded with the new names
REFERENCE_OPTS = {"attn": "plain8", "sign_groups": "legacy", "rounding": "onesided"}
# fixed constants (no command-line switch): head rows per LDLQ call and experts per lockstep rounding call (memory only;
# chunking does not change the result)
FIXED = ("head_chunk", "expert_chunk")
# recipe keys that only cut the work into pieces (memory, scheduling; the result is the same for any value): recorded,
# never a deviation from the decided recipe, never set by a model's recipe block. tap_chunk = experts per Hessian tap
# and per claim (--tap-chunk)
CHUNKING = FIXED + ("tap_chunk",)
MAX_BATCH_TOKENS = 32768   # max --calib-bs x row length per batch
MOE_KEEP_10 = 512   # default routed-expert beam keep for t3p5/t4/t5/t6 in FITQ 1.0


def effective_moe_keep(a) -> int:
    """Resolved --moe-keep for this run: explicit CLI value if given (>= 0; 0 = off), else 512 in FITQ 1.0 and 0 in 0.1/0.2."""
    v = getattr(a, "moe_keep", None)
    if v is not None:
        if v < 0:
            raise SystemExit(f"--moe-keep {v}: must be >= 0 (0 = off / full spec keep)")
        return int(v)
    return MOE_KEEP_10 if getattr(a, "format", "0.1") == "1.0" else 0


def effective_moe_experts(a) -> str:
    """Resolved --moe-experts: explicit CLI value if given, else 'onesided' in FITQ 1.0 and 'twosided' in legacy formats."""
    v = getattr(a, "moe_experts", None)
    if v is not None:
        return v
    return "onesided" if getattr(a, "format", "0.1") == "1.0" else "twosided"


def effective_hout_experts(a) -> str:
    """Resolved --hout-experts for building H_out: explicit CLI value if given, else 'off' when routed experts are
    one-sided (skips routed-expert H_out, ~5x faster/smaller), else 'loop'."""
    v = getattr(a, "hout_experts", None)
    if v is not None:
        return v
    return "off" if effective_moe_experts(a) == "onesided" else "loop"


def vision_record(name: str, tensor: torch.Tensor, mode: str):
    """Store one vision-tower tensor according to --vision (exact | int8row | plain8):
    - exact: ExactTensor as shipped;
    - int8row: 2D .weight matrices as TableRowsTensor(kind='int8row') (u8 + fp16 per-row scale), 1D/conv/non-weight exact;
    - plain8: 2D .weight matrices with shape multiples of 16 as unrotated Plain8Tensor (rot_in=1, rot_out=1), else exact."""
    from fitq.format.records import ExactTensor, Plain8Tensor
    if mode == "exact" or not name.endswith(".weight") or tensor.ndim != 2:
        return ExactTensor(name=name, tensor=tensor, role="vision")
    from fitq.format.tables import int8_rows
    if mode == "int8row":
        vrec, _ = int8_rows(name, tensor, role="vision")
        return vrec
    if mode == "plain8":
        if tensor.shape[0] % 16 == 0 and tensor.shape[1] % 16 == 0:
            vrec, _ = int8_rows(name, tensor, role="vision")
            return Plain8Tensor(name=name, layer=-1, shape=tuple(tensor.shape), u8=vrec.data, s_row=vrec.scale,
                                sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="vision")
        return ExactTensor(name=name, tensor=tensor, role="vision")
    raise SystemExit(f"--vision {mode!r}: expected exact, int8row, or plain8")


class _GptqV2Action(argparse.Action):
    """Shorthand --gptq-v2 flag expanding cleanly to --upstream-lambda 1.0 --upstream-rho 0.0 --upstream-stages input."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        namespace.upstream_lambda = 1.0
        namespace.upstream_rho = 0.0
        namespace.upstream_stages = "input"


GPTQ_V2_KEYS = frozenset({"upstream_lambda", "upstream_rho", "upstream_stages"})


def _bits_arg(raw: str) -> int | float:
    """Parse --bits for argparse: accepts FITQ 1.0 trellis widths (2, 2.5, 3, 3.5, 4, 5, 6), normalizing integers."""
    from fitq.format.codes import parse_bits
    try:
        return parse_bits(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _positive_int_arg(raw: str) -> int:
    try:
        v = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer >= 1, got {raw!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer >= 1, got {v}")
    return v


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, metavar="FILE",
                   help="the model's settings file (fitq/format/models/*.json; default: the one whose match.model_type "
                        "holds config.json's model_type); names and choices only, not a recipe key")
    p.add_argument("--bits", type=_bits_arg, required=True, metavar="{2,2.5,3,3.5,4,5,6}",
                   help="target FITQ trellis bit-width (2, 2.5, 3, 3.5, 4, 5, 6)")
    p.add_argument("--out", required=True, help="output model folder: model.fitq + the model's tokenizer / chat template "
                                                "/ config files (copied byte-exact, hashes in the header)")
    p.add_argument("--text", default=None, help="tokenized calibration text directory (tokens.pt + manifest.json)")
    p.add_argument("--text-legacy", default=None, help="bare int64 [rows, S] token file (.pt)")
    p.add_argument("--coverage", default=None, help="MoE: calibration coverage pool dir | none | legacy-tail")
    p.add_argument("--sampletext-root", default=None,
                   help="optional external text-pack package directory (for legacy manifest readers)")
    p.add_argument("--hout", default=None, help="output statistics from fitq.convert.hout (default: built in --work)")
    p.add_argument("--hout-internal", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--work", default=None, help="work directory (default: <out>.work); place on fast local storage")
    p.add_argument("--keep-work", action="store_true",
                   help="retain the <out>.work directory after final model.fitq write and verification succeed "
                        "(default: remove <out>.work after verification; never deleted on partial/budget exit 3 or error)")
    p.add_argument("--low-disk", action="store_true",
                   help="delete each work/layers/*.pt checkpoint immediately after copying its bytes into model.fitq "
                        "(disables crash-resume during final assembly; cannot be combined with --keep-work)")
    p.add_argument("--defer-work-cleanup", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--transient", default=None,
                   help="directory for transient layer data (hidden-state streams, expert-call files, in-run "
                        "statistics scratch; default: --work); keep fixed across resumes")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--code", default=None,
                   help="FITQ trellis code for --bits (default: t2 / t2p5 / t3 / t3p5 / t4 / t5 / t6)")
    p.add_argument("--format", default="1.0", choices=["1.0"],
                   help="FITQ container format snapshot (default: 1.0): unified header (meta.snapshot 1.0, "
                        "weights_sha256, stored-byte signature, stats in fitq_stats.json beside model.fitq) with all "
                        "7 canonical trellis codes (t2..t6)")
    p.add_argument("--allow-lowbit", action="store_true",
                   help="allow more than 1e9 weights at 2 / 2.5 bits in a single run")
    p.add_argument("--effort", default=DEFAULTS["effort"],
                   help="search effort label: 1x (default), 2x (asymmetric per-code max effort: t2=2048, t2p5=1024, "
                        "t3=512 constrained, t3p5..t6=1024 dense / --moe-keep routed), 4x (where defined), or keep<N> "
                        "(pins literal beam keep N at the spec's default unit). Recorded in every tensor entry")
    p.add_argument("--end", default=DEFAULTS["end"], choices=[None, "widened", "constrained"])
    p.add_argument("--kernel", default=DEFAULTS["kernel"], choices=["auto", "generic"])
    p.add_argument("--trunc-rerun", default="off", choices=["off", "pm_viterbi"],
                   help="handling when a fast encoder kernel's candidate buffer truncates under ties: off = hard error "
                        "(default) | pm_viterbi = re-run those sequences on the reference pm_viterbi kernel (counted, logged)")
    p.add_argument("--spot-rule", default="calls", choices=["calls", "seqhash"],
                   help="which sequences the standing spot-check re-encodes on reference kernels: calls = periodic sample "
                        "(default) | seqhash = every sequence whose target hash is 0 mod --spot-every (batch-independent)")
    p.add_argument("--spot-every", type=int, default=140,
                   help="seqhash spot-check rate: 1 in N sequences (default: 140)")
    p.add_argument("--spot-log", default=None,
                   help="append the hash of every spot-checked sequence to this file (seqhash only)")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"], help="rotation sign seed")
    p.add_argument("--damp", type=float, default=DEFAULTS["damp"])
    p.add_argument("--damp-out", type=float, default=DEFAULTS["damp_out"])
    p.add_argument("--lazy", type=int, default=DEFAULTS["lazy"])
    p.add_argument("--calib-bs", type=int, default=DEFAULTS["calib_bs"], help="rows per calibration forward batch")
    p.add_argument("--calib-n", type=int, default=DEFAULTS["calib_n"], help="base text rows (default: all rows)")
    p.add_argument("--row-len", type=int, default=None,
                   help="expected calibration row length in tokens (mismatched text/coverage rows are refused); "
                        "for long rows (8192/16384), set --calib-bs so bs x row_len <= 32768 tokens")
    p.add_argument("--moe-cover-cap", type=float, default=DEFAULTS["moe_cover_cap"])
    p.add_argument("--moe-cover-n", type=int, default=DEFAULTS["moe_cover_n"],
                   help="MoE coverage minimum N: coverage pool rows are read while an expert has fewer tokens; also the "
                        "shrink-blend constant (default: 2 x expert input dimension)")
    p.add_argument("--moe-eps", type=float, default=DEFAULTS["moe_eps"])
    p.add_argument("--cover-policy", default=None, metavar="POLICY.json", help=argparse.SUPPRESS)
    p.add_argument("--rot-in-max", type=int, default=DEFAULTS["rot_in_max"],
                   help="cap of the input Hadamard block size for all inputs (default: largest power-of-2 divisor of K)")
    p.add_argument("--single-node", action="store_true",
                   help="opt-in wide input Hadamard blocks on row-parallel inputs (o_proj, out_proj, down_proj, down) "
                        "for 1-2 node deployments (default caps cut inputs at 128 for out-of-the-box multi-node TP)")
    p.add_argument("--tp-safe", type=_positive_int_arg, default=1, metavar="N",
                   help="cap TP-cut input and output Hadamard blocks so TP=N shards never cross a Hadamard block "
                        "boundary (any integer N >= 1, default 1)")
    p.add_argument("--rot-out-max", type=int, default=DEFAULTS["rot_out_max"],
                   help="cap of the output Hadamard block size (default: 128; MoE experts require 128)")
    p.add_argument("--rounding", default=DEFAULTS["rounding"], choices=["twosided", "onesided"],
                   help="twosided (default: block LDLQ with output statistics, except --onesided and MoE "
                        "dense linears per --moe-dense) | onesided (input-Hessian LDLQ only; skips H_out)")
    p.add_argument("--onesided", default=None, help="comma list of linears rounded one-sided (default: the model "
                                                    "settings' rounding.onesided)")
    p.add_argument("--attn", default=DEFAULTS["attn"], choices=["packed", "plain8"],
                   help="attention / linear-attn / shared-expert storage mode: packed (default) | plain8")
    p.add_argument("--sign-groups", default=DEFAULTS["sign_groups"], choices=["pinned", "legacy"],
                   help="shared-expert input sign grouping: pinned (default, shared gate/up signs) | legacy")
    p.add_argument("--hout-seed", type=int, default=DEFAULTS["hout_seed"])
    p.add_argument("--hout-labels", type=int, default=DEFAULTS["hout_labels"],
                   help="label draws per position of the output statistics (built here or given by --hout), the "
                        "statistics averaged over them (fitq.convert.hout; default 1)")
    p.add_argument("--hout-experts", default=None, choices=["off", "loop", "grouped_seq"],
                   help="the arithmetic the output statistics must have (fitq.convert.hout --experts; the manifest's `arith`): "
                        "off = skip routed-expert H_out (default when --moe-experts onesided); loop / grouped_seq = "
                        "build routed-expert H_out. When omitted under --moe-experts onesided, any existing hout dir "
                        "(with or without routed-expert H_out) is accepted")
    p.add_argument("--hout-sums", default="ieee", choices=["ieee", "bf16", "split"],
                   help="the statistics' product / sum arithmetic the output statistics must have (fitq.convert.hout --sums; "
                        "the manifest's `arith`): statistics of another arithmetic are refused; built here with it. "
                        "Recipe key hout_sums when not ieee")
    p.add_argument("--role-code", action="append", default=[],
                   metavar="ROLE=CODE[:EFFORT]|ROLE=plain8|ROLE=plain6|ROLE=exact|experts=asis",
                   help="per-role code of the trunk (policy, per-tensor widths; repeatable): ROLE one of the "
                        "model's packed trunk roles (settings role_code_roles, e.g. attn, linear_attn, mlp, shared, "
                        "experts); CODE a code "
                        "(t2..t6) with its effort, plain8 (8-bit, one-sided), or exact (as shipped, from the checkpoint; "
                        "not for experts; experts take plain8 or trellis codes); other roles keep --bits / --code; "
                        "MTP layers keep --mtp, the head --head")
    p.add_argument("--width-map", default=None, metavar="FILE",
                   help="budget mode: per-tensor / per-group widths (qf-widthmap/1 JSON; fitq/convert/widthmap.py); wins "
                        "over --role-code and over the --protect floor (tiny-exact still applies)")
    p.add_argument("--allow-split-groups", action="store_true",
                   help="--width-map: allow different codes inside a single expert group (per-expert widths). "
                        "Recorded as recipe.width_map.allow_split")
    p.add_argument("--protect", default="auto", choices=["auto", "on", "off"],
                   help="protection rule (fitq/convert/protect.py): tiny every-token tensors are stored exact; "
                        "auto = every-token tensors above the bulk usage threshold get a 4-bit floor; "
                        "on = all every-token tensors get the floor; off = disabled")
    p.add_argument("--protect-tensor-frac", type=float, default=1e-4,
                   help="--protect: an every-token tensor below this share of the (estimated) file is tiny")
    p.add_argument("--protect-role-frac", type=float, default=1e-3,
                   help="--protect: every-token tensors of a role whose whole-model total is below this share are tiny")
    p.add_argument("--protect-small", default="exact", choices=["exact", "plain8"],
                   help="--protect: how tiny every-token tensors are stored")
    p.add_argument("--protect-tiny-exempt", default="", metavar="ROLE[,ROLE]",
                   help="--protect: comma-separated trunk roles exempt from the tiny-exact override (keep the "
                        "role table or width map width instead; e.g. `mixer,ple_proj`)")
    p.add_argument("--protect-bulk-factor", type=float, default=10.0,
                   help="--protect auto: floor when usage share >= this x the size-weighted usage of the packed bulk")
    p.add_argument("--layer-diag", action="store_true",
                   help="enable per-layer quality diagnostic (fitq/convert/quality.py; off by default; also enabled "
                        "implicitly when --check-text or --dense-only is given)")
    p.add_argument("--quality-rows", type=int, default=4,
                   help="per-layer quality diagnostic (when --layer-diag / --check-text is on): "
                        "calibration rows held for it (0 = off); does not alter output weights")
    p.add_argument("--quality-tokens", type=int, default=256, help="--quality-rows: first positions of each held row")
    p.add_argument("--quality-warn", type=float, default=2.0,
                   help="emit a quality warning when a layer's isolated error is > this x the median of its neighbours")
    p.add_argument("--check-text", default=None,
                   help="per-layer check rows (int64 token ids [rows, S], torch.save) disjoint from the sample "
                        "text (verified by hash at start); without it the figures are labelled in-sample")
    p.add_argument("--expert-stats", default="blend", choices=["blend", "routed", "all"],
                   help="routed-expert input statistics: blend = routed tokens shrunk toward layer-wide tokens by "
                        "coverage (default) | routed = routed tokens only | all = all tokens of the layer")
    p.add_argument("--block-order", default="storage", choices=["storage", "input"],
                   help="LDLQ 16-column block visit order: storage (default) | input (descending diag(H_in), "
                        "results restored to storage order)")
    p.add_argument("--upstream-lambda", type=float, default=0.0,
                   help="asymmetric upstream-error compensation weight (off = 0). Runs a second hidden-state stream "
                        "through compressed layers so dense linears minimize E||Q(x + lambda*eta) - W(x + rho*eta)||^2 "
                        "(lambda=1, rho=1-beta corresponds to GPTAQ/QEP). Requires --mode streamed, --pipeline 0")
    p.add_argument("--upstream-rho", type=float, default=0.0,
                   help="--upstream-lambda: share of upstream error kept in the target")
    p.add_argument("--upstream-ridge", type=float, default=None,
                   help="--upstream-lambda: relative ridge a / mean diag(G0) of the correction (default: --damp)")
    p.add_argument("--upstream-stages", default="layer", choices=["layer", "input"],
                   help="--upstream-lambda: layer = upstream error from earlier layers only | input = sequential "
                        "per-input-group capture within each layer (q/k/v, o, gate/up, down)")
    p.add_argument("--gptq-v2", action=_GptqV2Action,
                   help="shorthand for GPTQ-v2 / asymmetric error compensation: expands to "
                        "--upstream-lambda 1.0 --upstream-rho 0.0 --upstream-stages input")
    p.add_argument("--dense-only", action="store_true",
                   help="diagnostic check: with --layers, round dense parts only (routed experts stay original) and write no file")
    p.add_argument("--vision", default=DEFAULTS["vision"], choices=["exact", "int8row", "plain8", "omit"],
                   help="vision tower weights: exact (default, as shipped) | int8row (2D .weight matrices as u8 + fp16 "
                        "per-row scales, 1D norms/biases & convs exact; ~2x smaller) | plain8 (16-aligned 2D .weight "
                        "matrices as unrotated plain8, others exact) | omit (drop all vision-tower tensors)")
    p.add_argument("--moe-dense", default=DEFAULTS["moe_dense"], choices=["onesided", "twosided"],
                   help="MoE models: dense linears one-sided (default) or two-sided (routed experts use --moe-experts)")
    p.add_argument("--moe-experts", default=None, choices=["twosided", "onesided"],
                   help="MoE models, trunk layers: routed experts onesided (default, skips routed-expert H_out) "
                        "or twosided; dense linears follow --moe-dense; --rounding onesided forces one-sided everywhere")
    p.add_argument("--moe-keep", type=int, default=None, metavar="N",
                   help="MoE models, trunk routed experts (t3p5 / t4 / t5 / t6) without an explicit :EFFORT pin: max "
                        "beam keep N (default: 512; 0 = off / uncap to run effort; e.g. 256 for fast drafts). Dense / "
                        "attention / shared / head / MTP stay at their own effort (1024 on t3p5..t6 under --effort 2x)")
    p.add_argument("--mtp", default=DEFAULTS["mtp"], type=ends_value("mtp"), metavar="packed4|asshipped|omit|CODE[:EFFORT]",
                   help="MTP / drafting block: packed4 (default) = packed with the 4-bit code (t4), two-sided "
                        "(needs MTP output statistics); CODE[:EFFORT] = any FITQ code; asshipped = stored exact "
                        "(source dtype); omit = omit all mtp.* tensors (for external drafters such as DFlash2)")
    p.add_argument("--mtp-code", default=None, type=ends_value("mtp"), metavar="CODE[:EFFORT]",
                   help="--mtp packed4: explicit 4-bit code for the drafting block (equivalent to --mtp CODE[:EFFORT])")
    p.add_argument("--head", default=DEFAULTS["head"], type=ends_value("head"),
                   metavar="plain8|int8row|exact|packed4|CODE[:EFFORT]",
                   help="output layer (lm_head): plain8 (default), int8row (non-rotated per-row int8; required for "
                        "non-16-aligned shapes), exact (source dtype), packed4 (4-bit trellis), or CODE[:EFFORT]; "
                        "uses one-sided LDLQ on the head Hessian for rotated/packed modes")
    p.add_argument("--table", default=DEFAULTS["table"], type=ends_value("table"),
                   metavar="exact|int8row|CODE[:EFFORT]",
                   help="n-gram lookup table (PLE models): exact = as shipped (default) | int8row | CODE[:EFFORT] = "
                        "trellis-packed rows (packedrow; CUDA); one resumable part per shard")
    p.add_argument("--embedding", default="int8row", type=ends_value("embedding"),
                   metavar="int8row|exact|CODE[:EFFORT]",
                   help="token embedding: int8row (default) | exact (as shipped) | CODE[:EFFORT] = trellis-packed "
                        "rows (packedrow; CUDA)")
    p.add_argument("--layers", default=None,
                   help="a-b or a list 'a,b-c,d': convert only these decoder layers (partial file, flagged)")
    p.add_argument("--with-ends", action="store_true",
                   help="with --layers (last layer included, all layers forwarded): also include MTP, output layer, "
                        "embedding, and all non-decoder tensors")
    p.add_argument("--mode", default="streamed", choices=["streamed", "inmemory"])
    p.add_argument("--chunk-layers", type=int, default=2, help="--mode inmemory: layers built and kept per chunk")
    p.add_argument("--fingerprint", action="store_true",
                   help="also write original-basis weight fingerprints per layer")
    p.add_argument("--save-orig", action="store_true",
                   help="also save in-memory original-basis fp32 weights per layer to <work>/orig")
    p.add_argument("--budget-min", type=float, default=None, help="stop (exit 3, resumable) before exceeding this")
    p.add_argument("--expert-workers", action="store_true",
                   help="this process (the lead: capture, dense parts, file) shares each layer's routed-expert chunks "
                        "with card workers started with --worker on the same command (result identical)")
    p.add_argument("--worker", action="store_true",
                   help="card worker of a running --expert-workers conversion (same command and work dir): rounds "
                        "the expert chunks it claims, writes nothing else")
    p.add_argument("--swap-proof", default=None, metavar="JSON",
                   help="continue a run written by an earlier tree whose only differences are verified search-code "
                        "swaps (fitq/format/specs/search_swap.json; fitq.convert.runtime.swap)")
    p.add_argument("--swap-verify", type=int, default=None, metavar="LAYER",
                   help="with --worker on a scratch copy of a paused run: re-round the missing parts of layer LAYER "
                        "with this tree, then exit")
    p.add_argument("--allow-converter-upgrade", action="store_true",
                   help="allow resuming an existing --work directory after a converter code update when ONLY "
                        "package.sha256 differs in state.json (any version, config, recipe, model, or text mismatch "
                        "is still refused; original signature stays in state.json so later resumes also need this flag)")
    p.add_argument("--stop-before-write", action="store_true",
                   help="exit 4 once all layers are quantized and saved, before assembling model.fitq (rerun the same "
                        "command with --device cpu to assemble without a GPU)")
    p.add_argument("--write-procs", type=int, default=None,
                   help="worker processes for model.fitq assembly (byte-identical output for any count; 1 = serial; "
                        "default: up to 12 x 2 threads). Not a signature input")
    p.add_argument("--write-threads", type=int, default=2,
                   help="--write-procs > 1: torch / OpenMP threads per write process (serial write uses --threads)")
    p.add_argument("--write-reuse", default=None, metavar="INDEX",
                   help="fitq.convert.reuse index of a finished reference file: reuse byte-identical records instead "
                        "of re-encoding (verified by sha256; off by default)")
    p.add_argument("--read-threads", type=int, default=4,
                   help="threads reading each decoder layer's checkpoint tensors in 64 MiB pieces (0 = single-threaded)")
    p.add_argument("--idle-exit-min", type=float, default=None,
                   help="--worker: exit 3 after this many minutes without an open expert chunk (releases the card "
                        "while the lead captures; the run script restarts it when chunks exist)")
    p.add_argument("--pipeline", type=int, default=0, metavar="K",
                   help="--expert-workers lead, streamed MoE: capture up to K layers ahead; each captured layer's "
                        "dense part becomes a task (<transient>/capture/L###.dense.pt) any card process claims like an "
                        "expert chunk; with K layers open the lead works on the oldest like a worker until it is "
                        "assembled (result identical; not in the recipe, run.json only). 0 = the serial lead")
    p.add_argument("--lead-claim-idle-min", type=float, default=10.0, metavar="M",
                   help="--pipeline lead: it takes an open dense task or expert chunk itself only when no live --worker "
                        "(registered in <work>/workers) started, claimed or saved work, or polled for work (once a "
                        "minute while idle) within M minutes, or none is alive; meanwhile it waits for the workers (a "
                        "leftover chunk after a restart is theirs, not the lead's shared card's). 0 = it always takes "
                        "open work (the rule before). Scheduling only: not a signature input")
    p.add_argument("--lead-claim-grace-min", type=float, default=10.0, metavar="G",
                   help="--pipeline lead with --lead-claim-idle-min > 0: while no --worker has registered since its "
                        "own start (a restart, or a fresh start whose workers come only once the first calls exist), "
                        "it takes no open work for G minutes counted from when it first found open work; after G, or "
                        "once a worker registered and is gone again, the --lead-claim-idle-min rule alone. 0 = no "
                        "grace. Scheduling only: not a signature input")
    p.add_argument("--tap-chunk", type=int, default=DEFAULTS["tap_chunk"], metavar="N",
                   help="routed experts per Hessian tap and per claim (the unit a card process claims: <parts>/t####"
                        ".claim), a multiple of the 16 experts of a saved part. Smaller = more, shorter claims per "
                        "layer (better spread over the cards; each tap reads the layer's calls once more). The same "
                        "records for any N (each expert's statistics are its own); recorded as recipe.tap_chunk, so "
                        "the lead and its workers must agree (the signature refuses a mix)")
    p.add_argument("--stream-dirs", default=None, metavar="DIR0,DIR1",
                   help="streamed: the hidden-state stream files of parity 0 (<name>.h0.bin) in DIR0 and of parity 1 "
                        "in DIR1 (every layer reads one parity and writes the other: two drives share the stream "
                        "traffic; the calls and dense tasks stay in <transient>/capture). Default: <transient>/streams "
                        "for both. Recorded in <transient>/streams/placement.json at the first start; a resume or "
                        "a worker with other dirs is refused. Placement only: not a signature input")
    p.add_argument("--disk-floor", action="append", default=[], metavar="DIR=GB",
                   help="keep GB (1e9 bytes) free on the drive holding DIR (repeatable; e.g. the system disk =100): "
                        "before each layer's capture the lead checks every floor against what the run still writes "
                        "there (stream files not yet allocated; on the drive of <transient>/capture also the largest "
                        "layer's calls so far) and waits (assembling open layers, logging DISK FLOOR) until it holds. "
                        "Not a signature input")
    p.add_argument("--capture-spill", action="store_true",
                   help="streamed MoE (OFF by default: the recorded expert calls on the host, as before): the lead's "
                        "expert recorder writes each recorded call as a shard to <transient>/capture/L###.spill.* "
                        "at once (one call on the host), the calls file L###.calls.pt becomes the shards' index and "
                        "every reader (lead, --worker) streams the shards in the same order: the same records; costs "
                        "transient-disk bytes (= the calls file's). Not in the recipe or the signature (run.json only): "
                        "a work directory resumes with either setting and the lead and workers need not agree (a "
                        "reader takes a list or an index alike; only the lead writes calls files)")
    p.add_argument("--capture-shards", type=int, default=1, metavar="K",
                   help="streamed capture (OFF by default: 1 = the serial capture): each decoder layer's base and pool "
                        "rows cut into K slices of whole batches, taken by this process and the run's --worker "
                        "processes (one capture per card at a time) and merged in row order (fitq/convert/runtime/capshard.py): "
                        "the same expert calls, coverage and output rows; the input statistics differ only by the "
                        "order of fp64 additions. In the signature when > 1 (the lead and every --worker give the "
                        "same K; any number of processes, even the lead alone, runs the K slices). Not with the "
                        "correction, --position-weights, --round-from, --mode inmemory. With --record-to: "
                        "--worker processes take slices too")
    p.add_argument("--record-to", default=None, metavar="DIR",
                   help="capture once, round many (damage campaigns; not in the recipe): forward the ORIGINAL model "
                        "through the last --layers layer exactly as a conversion does and keep each --layers layer's "
                        "recording in DIR (L###.calls.pt + its spilled calls, L###.dense.pt = the input statistics, "
                        "recording.json = what was recorded from which inputs); nothing is rounded. Needs "
                        "--capture-spill, --mode streamed, the correction off")
    p.add_argument("--round-from", default=None, metavar="DIR",
                   help="a --record-to recording: round the --layers layers from it without any forward (its inputs "
                        "- model, text, pool, rows, batching, coverage rule - must be this run's); the same records "
                        "as a conversion of those layers. --expert-workers / --worker share the chunks as usual; the "
                        "recording is only read")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="within-layer MoE expert CPU offload: auto (default, triggers only when a layer's experts "
                        "exceed GPU VRAM headroom; zero overhead when they fit) | always (keep routed experts in "
                        "CPU RAM and stream chunks to GPU) | never (always load full layer onto GPU). "
                        "Execution/memory only: not a recipe or signature input")
    p.add_argument("--offload-expert-chunk", type=_positive_int_arg, default=None, metavar="N",
                   help="experts per GPU transfer chunk when --offload-experts is active (default: auto-sized to "
                        "<= 4 GiB/chunk, aligned to 16). Execution/memory only: not a recipe or signature input")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"],
                   help="how offloaded routed experts are held in host RAM: auto (default — uses mmap on POSIX when "
                        "supported and offload is not disabled, else copy) | mmap (read-only views into the "
                        "checkpoint's own mapped files) | copy (materialized private copy per process). "
                        "Execution/memory only: not a recipe or signature input")
    return p


def model_defaults(st=None) -> dict:
    """DEFAULTS with the model's own defaults: its --onesided list (settings rounding.onesided) and its recipe block
    (settings `recipe`: the switches measured to help on THAT model; no settings: the decided recipe)"""
    if st is None:
        return DEFAULTS
    return dict(DEFAULTS, onesided=",".join(st.onesided)) | {k: v for k, v in st.recipe.items() if k in DEFAULTS}


def apply_model_recipe(a, st, argv) -> None:
    """The settings' recipe block as defaults: every key is a convert option (its dest); an option given on the
    command line wins. Qwen's settings have no recipe block (the decided recipe = DEFAULTS)."""
    dests = {x.dest: x.option_strings for x in parser()._actions if x.option_strings}
    given = set(sys.argv[1:] if argv is None else argv)
    gptq_v2_on = "--gptq-v2" in given or getattr(a, "gptq_v2", False)
    for k, v in st.recipe.items():
        if k not in dests or k in CHUNKING:
            raise SystemExit(f"model settings {st.name}: recipe key {k!r} is not a convert option")
        if gptq_v2_on and k in GPTQ_V2_KEYS:
            continue
        if not any(o in given or any(g.startswith(o + "=") for g in given) for o in dests[k]):
            setattr(a, k, v)


# Architecture-kind defaults: dense models enable upstream error correction; MoE models keep upstream correction
# off and round dense projections two-sided (requiring --coverage DIR | auto | none). Only applied when neither the
# CLI nor the model's recipe block sets the switch; --mode inmemory dense runs keep upstream correction off.
KIND_DEFAULTS = {"dense": {"upstream_lambda": 0.5, "upstream_rho": 0.25}, "moe": {"moe_dense": "twosided"}}


def code_set_of(a) -> str:
    """the code set ("0.1" / "0.2") of the run's --format (1.0 runs take every 0.2 code and kind)"""
    from fitq.format.codes import code_set
    return code_set(getattr(a, "format", "0.1"))


def kind_defaults(a, st, argv) -> None:
    if code_set_of(a) not in ("0.2", "1.0"):
        return
    dests = {x.dest: x.option_strings for x in parser()._actions if x.option_strings}
    given = set(sys.argv[1:] if argv is None else argv)
    gptq_v2_on = "--gptq-v2" in given or getattr(a, "gptq_v2", False)
    kind = "moe" if st.moe else "dense"
    if kind == "dense" and a.mode != "streamed":
        return
    for k, v in KIND_DEFAULTS[kind].items():
        if (gptq_v2_on and k in GPTQ_V2_KEYS) or k in st.recipe or any(
                o in given or any(g.startswith(o + "=") for g in given) for o in dests[k]):
            continue
        setattr(a, k, v)


def role_checks(a, moe: bool) -> None:
    """Startup refusals of a process's role switches (lead --expert-workers [--pipeline K], card --worker, --dense-only,
    the correction), from the arguments and the model kind alone; drivers check their emitted lines with it
    (tests/test_conv02_lines.py)."""
    if a.pipeline < 0 or (a.pipeline and (not a.expert_workers or a.mode != "streamed")):
        raise SystemExit(f"--pipeline {a.pipeline}: K >= 1 is for the lead of a streamed conversion with card "
                         f"workers (--expert-workers, --mode streamed; --worker processes take no --pipeline); "
                         f"0 = off")
    if (a.upstream_lambda or a.upstream_rho) and (a.upstream_lambda < 0 or a.upstream_rho < 0 or a.mode != "streamed"
                                                  or a.pipeline):
        raise SystemExit("--upstream-lambda / --upstream-rho: >= 0, --mode streamed, --pipeline 0 (the compressed "
                         "stream of layer l must exist before layer l+1's capture; --expert-workers / --worker are fine: "
                         "routed experts stay original in that stream)")
    if a.dense_only and (not a.layers or a.expert_workers or a.worker or a.mode != "streamed"):
        raise SystemExit("--dense-only: a check of some --layers in one streamed process (no workers), no file")
    if a.worker and a.expert_workers:
        raise SystemExit("--worker and --expert-workers are exclusive (one lead, any number of workers)")
    if a.swap_verify is not None and (not a.worker or a.swap_proof):
        raise SystemExit("--swap-verify: a --worker on a scratch copy of the paused run (tools swap_check.py), without "
                         "--swap-proof (it makes the proof)")
    k = getattr(a, "capture_shards", 1)
    up_input = bool((a.upstream_lambda or a.upstream_rho) and getattr(a, "upstream_stages", "layer") != "layer")
    if k < 1 or (k > 1 and (a.mode != "streamed" or up_input or a.round_from)):
        raise SystemExit(f"--capture-shards {k}: K >= 1; K > 1 only for a streamed capture without "
                         f"--upstream-stages input and not with --round-from (nothing is captured)")


def _mtp_ctx(ctx, mtp_choice, a):
    """Shared MTP LayerCtx for both lead and expert-worker paths: applies --mtp choice, clears trunk-only
    role/width/protect/moe_keep overrides, matches effective_moe_experts(a), and starts with fresh signs_done."""
    return dataclasses.replace(
        ctx,
        choice=mtp_choice,
        role_choice={},
        width_choice={},
        protect=None,
        experts_twosided=effective_moe_experts(a) == "twosided",
        moe_keep=0,
        signs_done=set(),
    )


def recipe_of(a, choice, st=None) -> dict:
    defaults = model_defaults(st)
    if a.onesided is None:
        a.onesided = defaults["onesided"]
    if getattr(a, "single_node", False):
        a.rot_in_sharded_max = None
    else:
        a.rot_in_sharded_max = validate_rot_in_sharded_max(getattr(a, "rot_in_sharded_max", DEFAULTS["rot_in_sharded_max"]))
    r = {k: canonical_value(getattr(a, k)) if k in CODE_OPTS else getattr(a, k, DEFAULTS[k]) for k in DEFAULTS}   # names: new only
    r.update(effort=choice.effort, end=choice.end, code=choice.name, bits=a.bits)
    dev = {}
    if getattr(a, "single_node", False):
        dev["single_node"] = True
    if getattr(a, "tp_safe", 1) != 1:
        r["tp_safe"] = dev["tp_safe"] = int(a.tp_safe)
    if getattr(a, "format", "0.1") != "0.1":   # recorded only for 0.2/1.0 files (0.1 files keep their recipe keys)
        r["format"] = dev["format"] = a.format
    for k, v in defaults.items():
        if v is not None and getattr(a, k) != v and k not in CHUNKING:   # chunking: recorded, never a deviation
            dev[k] = canonical_value(getattr(a, k)) if k in CODE_OPTS else getattr(a, k)
    if a.code is not None and canonical_value(a.code) != choice.name:
        dev["code"] = choice.name
    from fitq.format.codes import code_info, default_code, default_effort, load_spec
    if choice.name != default_code(a.bits):
        dev["code"] = choice.name
    cs = code_set_of(a)
    want = (default_effort(choice.name, cs) if cs in ("0.2", "1.0")
            else load_spec(choice.name, cs).DEFAULT_EFFORT)
    if choice.effort != want:
        dev["effort"] = choice.effort
    if choice.end != code_info(choice.name)["ends"][0]:
        dev["end"] = choice.end
    for k in ("text_legacy", "hout_legacy", "layers", "with_ends", "dense_only"):
        if getattr(a, k, None):
            dev[k] = (Path(getattr(a, k)).name if k in ("text_legacy", "hout_legacy")   # no machine path in the file
                      else getattr(a, k))
    if a.coverage in ("none", "legacy-tail"):
        dev["coverage"] = a.coverage
    if a.trunc_rerun != "off":   # not a recipe key: recorded only when on, as a deviation from the decided recipe
        dev["trunc_rerun"] = a.trunc_rerun
    if a.spot_rule != "calls":   # recorded only when not today's rule
        dev["spot_rule"] = f"{a.spot_rule}/{a.spot_every}"
    if a.expert_stats != (st.recipe.get("expert_stats", "blend") if st else "blend"):   # not the model's own
        r["expert_stats"] = dev["expert_stats"] = a.expert_stats
    if a.hout_experts is not None and a.hout_experts != "loop":   # recorded only when explicitly not loop
        r["hout_experts"] = dev["hout_experts"] = a.hout_experts
    if a.hout_sums != "ieee":      # recorded only when not today's statistics arithmetic
        r["hout_sums"] = dev["hout_sums"] = a.hout_sums
    me = effective_moe_experts(a)
    me_default = "onesided" if getattr(a, "format", "0.1") == "1.0" else "twosided"
    if getattr(a, "format", "0.1") == "1.0" or me != "twosided":
        r["moe_experts"] = me
    if me != me_default:
        dev["moe_experts"] = me
    mk = effective_moe_keep(a)
    mk_default = MOE_KEEP_10 if getattr(a, "format", "0.1") == "1.0" else 0
    if getattr(a, "format", "0.1") == "1.0" or mk != 0:
        r["moe_keep"] = mk
    if mk != mk_default:
        dev["moe_keep"] = mk
    if a.upstream_lambda or a.upstream_rho:   # study option: recorded only when on (off = the decided recipe's keys)
        r["upstream"] = dev["upstream"] = dict(form="measured-eta/layer", lam=a.upstream_lambda, rho=a.upstream_rho,
                                               **({} if a.upstream_ridge is None else {"ridge": a.upstream_ridge}),
                                               **({} if a.upstream_stages == "layer" else {"stages": a.upstream_stages}))
    if st is not None and st.recipe:   # the model's own defaults (settings recipe block), with its settings file
        r["model_recipe"] = dict(settings=st.record(), switches=dict(sorted(st.recipe.items())))
    if a.role_code:              # recorded only when given: the decided recipe's files keep their recipe keys
        r["role_code"] = dev["role_code"] = role_code_table(a.role_code, st, default_effort_override=a.effort)
    if a.mtp_code:               # recorded only when given (default: the 4-bit default code, the decided recipe's keys)
        r["mtp_code"] = dev["mtp_code"] = canonical_value(a.mtp_code)
    if a.block_order != "storage":   # study arm L1: recorded only when on
        r["block_order"] = dev["block_order"] = a.block_order
    if getattr(a, "width_map", None):   # recorded only when given (budget mode)
        from fitq.convert.widthmap import read as width_read   # the resolved choices are added by main (recipe.width_map.choices)
        dev["width_map"] = dict(sha256=width_read(a)[1], allow_split=a.allow_split_groups)
        r["width_map"] = dict(dev["width_map"])
    if getattr(a, "embedding", "int8row") != "int8row":   # recorded only when not the default int8 rows
        r["embedding"] = dev["embedding"] = canonical_value(a.embedding)
    r["deviations"] = dev
    return r


def role_code_table(specs: list, st=None, default_effort_override: str | None = None) -> dict:
    """--role-code values -> {role: "code:effort" | "plain8" | "plain6" | "exact" | "asis"}, checked (unknown role /
    code / effort, duplicate role, exact for routed experts, or retired kinds in FITQ 1.0 raise hard errors).
    ROLE: a trunk role of the model (settings role_code_roles; no settings: any packed trunk role of fitq.convert.roles)."""
    from fitq.format import codes
    from fitq.format.codes import code_info, default_effort, effort_ok, efforts_of, resolve_effort
    from fitq.convert.roles import PACKED_ROLES
    roles = st.role_code_roles if st is not None else tuple(sorted(PACKED_ROLES - {"mtp_fc"}))
    out = {}
    for s in specs:
        role, sep, val = s.partition("=")
        if not sep or role not in roles:
            raise SystemExit(f"--role-code {s!r}: ROLE=CODE[:EFFORT] with ROLE one of {list(roles)} (MTP "
                             f"layers follow --mtp, the head --head)")
        if role in out:
            raise SystemExit(f"--role-code: role {role} given twice")
        if val == "asis":
            if codes.SNAPSHOT == "1.0":
                raise SystemExit(f"--role-code {s!r}: asis (nvfp4 / mxfp8) is retired in FITQ 1.0 (0.2 only); "
                                 f"encode to FITQ 1.0 trellis / plain8")
            if role != "experts" or codes.SNAPSHOT != "0.2":
                raise SystemExit(f"--role-code {s!r}: asis (keep as released, nvfp4 / mxfp8) is for the routed experts "
                                 f"of a block-scaled source, FITQ 0.2 (--format 0.2)")
            out[role] = val
            continue
        if val in ("plain8", "plain6", "exact"):
            if role == "experts" and val == "exact":
                raise SystemExit("--role-code experts=exact: the routed experts are packed / plain 6 / plain 8")
            if role == "experts" and codes.SNAPSHOT not in ("0.2", "1.0"):
                raise SystemExit(f"--role-code experts={val}: plain routed experts are FITQ 0.2 (--format 0.2)")
            if val == "plain6" and codes.SNAPSHOT != "0.2":
                if codes.SNAPSHOT == "1.0":
                    raise SystemExit(f"--role-code {s!r}: plain6 is retired in FITQ 1.0 (0.2 only); use t6")
                raise SystemExit(f"--role-code {s!r}: plain6 is FITQ 0.2 (--format 0.2)")
            out[role] = val
            continue
        code, _, effort = val.partition(":")
        code = codes.code_name(code)   # an old spelling is an alias: the table carries the new name
        try:
            code_info(code)
        except ValueError as e:
            raise SystemExit(f"--role-code {s!r}: {e} (or plain8, plain6, exact)") from None
        if not effort:
            effort = resolve_effort(code, default_effort_override, fallback_default=True) or default_effort(code)
        if not effort_ok(code, effort):
            raise SystemExit(f"--role-code {s!r}: effort {effort!r}; {code} has {efforts_of(code)}")
        out[role] = f"{code}:{effort}"
    return dict(sorted(out.items()))


def role_choices(a, choice, st=None) -> dict:
    """{role: CodeChoice | "plain8" | "plain6" | "exact"} of --role-code (a role at the file's own code and effort
    reuses `choice`, so its tensors are rounded exactly as without the option)."""
    from fitq.format.codes import CodeChoice
    out = {}
    for role, v in (role_code_table(a.role_code, st, default_effort_override=a.effort) if a.role_code else {}).items():
        if v in ("plain8", "plain6", "exact", "asis"):
            out[role] = v
            continue
        code, _, effort = v.partition(":")
        if code == choice.name and effort == choice.effort:
            out[role] = choice
            continue
        try:
            out[role] = CodeChoice(code, effort, a.end if code == choice.name else None, a.kernel)
        except ValueError as e:
            raise SystemExit(f"--role-code {role}={v}: {e}") from None
    return out


# the storage names --mtp / --head / --table / --embedding take besides CODE[:EFFORT]
END_NAMED = {"mtp": ("packed4", "asshipped", "omit"), "head": ("plain8", "plain6", "packed4", "int8row", "exact"),
             "table": ("exact", "int8row", "int6row", "packed4row"), "embedding": ("int8row", "int6row", "exact")}


def ends_value(opt: str):
    """argparse type of --mtp / --head / --table / --embedding: a name of END_NAMED[opt] or CODE[:EFFORT] with CODE a
    code name of any snapshot (the snapshot and the effort are checked by ends_choice once --format is known); anything
    else is refused at parse time (e.g. the retired `--mtp exact`)."""
    def check(value: str) -> str:
        from fitq.format.codes import CODES, CODES_02, PUBLIC_NAME, TEST_CODES
        if value in END_NAMED[opt] or value.partition(":")[0] in {**CODES, **CODES_02, **PUBLIC_NAME, **TEST_CODES}:
            return value
        raise argparse.ArgumentTypeError(f"{value!r}: one of {list(END_NAMED[opt])} or CODE[:EFFORT]")
    return check


def ends_choice(opt: str, value: str, kernel: str = "auto"):
    """--mtp / --head / --table / --embedding value -> one of END_NAMED[opt], or the CodeChoice of packed4 /
    packed4row (the run's 4-bit code, codes.default_code(4), i.e. t4 in FITQ 1.0) or of
    CODE[:EFFORT]; an unknown name, code or effort: SystemExit."""
    from fitq.format.codes import CodeChoice, default_code
    if value not in END_NAMED[opt]:
        code, _, effort = value.partition(":")
        try:
            return CodeChoice(code, effort or None, None, kernel)
        except ValueError as e:
            raise SystemExit(f"--{opt} {value!r}: {e} (or one of {list(END_NAMED[opt])})") from None
    if value in ("packed4", "packed4row"):
        return CodeChoice(default_code(4), None, None, "auto" if opt == "table" else kernel)
    return value


def read_only_refusals(uses) -> list:
    """options carrying any code in codes.READ_ONLY_02 (empty in FITQ 1.0)."""
    from fitq.format.codes import READ_ONLY_02, CodeChoice
    return sorted({f"{o} {c.name}" for o, c in uses if isinstance(c, CodeChoice) and c.name in READ_ONLY_02})


def exact_stored(stats: dict, width_choice: dict) -> set:
    """checkpoint names written exact from the checkpoint beyond the role table: protected to exact (--protect) or
    mapped exact (--width-map); records_out skips a name already written by the layers"""
    out: set[str] = set()
    for k, v in stats.items():
        if v.get("protected") == "exact":
            out.add(k)
            out.add(k + ".weight")
    for u, c in width_choice.items():
        if c == "exact":
            out.add(u)
            out.add(u + ".weight")
    return out


def hout_expect(model_id: dict, rows_text: dict, seed: int, labels: int, posw: dict | None = None,
                experts: str = "loop", sums: str = "ieee") -> dict:
    """What the output statistics must have been built for (fitq.convert.sources.HoutSource checks the manifest): model,
    text rows, label seed, and K > 1 label draws (`labels_k`; one draw records no key, HoutSource reads its absence as
    1 on both sides, so a single-draw directory is refused under K > 1 and a K > 1 directory under K = 1), and the
    position weights' record (--position-weights; None both ways when off, so a weighted directory is refused by an
    unweighted conversion and the reverse), and the statistics' arithmetic (`arith`, fitq.convert.hout.arith_record:
    includes non-default `experts`/`sums` plus active fast DeltaNet kernel versions `fla`/`causal_conv1d` when
    installed in this environment): any other arithmetic is refused."""
    from fitq.convert.hout import arith_record
    arith = arith_record(experts, sums)
    expect = {"model": json.loads(json.dumps(model_id)), "text": rows_text, "seed": seed,
              "position_weights": json.loads(json.dumps(posw)) if posw is not None else None,
              "arith": arith or None}
    if labels > 1:
        expect["labels_k"] = labels
    return expect


def banner(rec: dict):
    dev = rec["deviations"]
    print("=" * 100)
    print(f"fitq.convert.driver: code {rec['code']} ({rec['bits']} bits) effort {rec['effort']} end {rec['end']}")
    if not dev:
        print("decided recipe: no deviations")
    else:
        print("DEVIATIONS FROM THE DECIDED RECIPE (stored in the file):")
        for k, v in sorted(dev.items()):
            tag = (" [TEST-ONLY]" if k == "hout_legacy" else
                   " [REFERENCE]" if k in REFERENCE_OPTS or k in ("text_legacy", "code") else "")
            print(f"  {k} = {v}{tag}")
    print("=" * 100, flush=True)


def fp32_ieee(set_: bool = True) -> dict:
    """Every fp32 matmul / convolution of the conversion in IEEE arithmetic (TF32 off everywhere; the old
    hout.py's TF32 distorted the low layers' statistics). Sets (set_) and asserts; the record goes into the signature.
    Called again before the file is written (set_=False): a library that switched TF32 on mid-run is a hard error."""
    rec = set_ieee_fp32(set_=set_)
    if any(v != "ieee" for v in rec.values()):
        raise SystemExit(f"fp32 arithmetic is not IEEE: {rec}")
    return rec


def set_l1(a, choice):
    """--block-order (off by default): set process-wide (twosided.BLOCK_ORDER, read by round_items)."""
    from fitq.convert import twosided
    twosided.BLOCK_ORDER = a.block_order


def layer_set(layers: str | None, L: int) -> tuple[list, bool]:
    """--layers (e.g. '0-3,7') -> (the decoder layers this run rounds, partial = not every layer)"""
    if not layers:
        return list(range(L)), False
    sel = set()
    for part in layers.split(","):
        lo, _, hi = part.partition("-")
        sel.update(range(int(lo), int(hi or lo) + 1))
    if not sel or min(sel) < 0 or max(sel) >= L:
        raise SystemExit(f"--layers {layers}: decoder layers are 0-{L - 1}")
    todo = sorted(sel)
    return todo, todo != list(range(L))
