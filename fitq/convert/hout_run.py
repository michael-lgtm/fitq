# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Output statistics in their own process (called by fitq.convert.driver).

fitq.convert.hout.build needs deterministic GPU algorithms (torch.use_deterministic_algorithms and the cuBLAS workspace
setting CUBLAS_WORKSPACE_CONFIG=:4096:8, which must be set before CUDA starts; HoutBuild measured the SDPA backward to
be run-to-run nondeterministic otherwise). The conversion itself must keep the default cuBLAS settings (the reference
stores were made with them: A1). So convert runs the statistics here, in a child process with that environment.

    python -m fitq.convert.hout_run --model DIR --ids FILE.pt --text-json FILE.json --out DIR --work DIR --seed S
                              [--hout-labels K] [--budget-min M]
exit 3 = budget reached (resumable), 0 = done.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-settings", default=None, help="the model's settings file (default: matched by model_type)")
    p.add_argument("--ids", required=True)
    p.add_argument("--text-json", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--hout-labels", type=int, default=1, help="label draws per position (fitq.convert.hout.build labels)")
    p.add_argument("--budget-min", type=float, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--experts", default="off", choices=["off", "on", "loop", "grouped_seq"], help="fitq.convert.hout --experts")
    p.add_argument("--sums", default="ieee", choices=["ieee", "bf16", "split"], help="fitq.convert.hout --sums")
    p.add_argument("--row-chunk", default="auto", help="fitq.convert.hout --row-chunk (default: auto)")
    p.add_argument("--chunk-mem-gib", type=float, default=None)
    p.add_argument("--chunk-dir", default=None)
    p.add_argument("--mem-divisor", type=int, default=1)
    p.add_argument("--segment", default="auto", help="fitq.convert.hout --segment (default: auto)")
    p.add_argument("--offload-experts", default="auto", choices=["auto", "always", "never"],
                   help="within-layer MoE expert CPU offload: auto (default) | always | never")
    p.add_argument("--offload-expert-chunk", type=int, default=None, metavar="N",
                   help="experts per GPU transfer chunk when --offload-experts is active")
    p.add_argument("--expert-source", default="auto", choices=["auto", "mmap", "copy"],
                   help="how offloaded routed experts are held in host RAM: auto (default — mmap on POSIX when supported) | mmap | copy")
    p.add_argument("--text-dir", default=None, help="optional calibration text directory for kl_mask.pt loading")
    p.add_argument("--kl-mask", default="auto", choices=["auto", "off"],
                   help="assistant-only Fisher mask: auto (default, load kl_mask.pt or infer) | off")
    p.add_argument("--width-map", default=None, metavar="FILE",
                   help="width-map JSON; skips H_out hooks on linears pinned to exact/plain8/plain6")
    a = p.parse_args()
    if a.offload_expert_chunk is not None and a.offload_expert_chunk < 1:
        sys.exit(f"hout_run: --offload-expert-chunk must be >= 1, got {a.offload_expert_chunk}")
    if a.experts == "on":
        a.experts = "loop"
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        sys.exit("hout_run: CUBLAS_WORKSPACE_CONFIG must be :4096:8 (set by fitq.convert.driver)")
    import torch

    from fitq.convert import hout
    from fitq.convert.arch import load_arch
    from fitq.convert.driver import fp32_ieee
    torch.set_num_threads(6)
    precision = fp32_ieee()
    arch = load_arch(
        a.model,
        a.device,
        settings=a.model_settings,
        offload_experts=a.offload_experts,
        offload_expert_chunk=a.offload_expert_chunk,
        expert_source=a.expert_source,
        tap_chunk=0,
    )
    from fitq.budget.memory import estimate_hout_segment_terms, hout_offload_vram_headroom_bytes
    _, _hout_acc_b, _max_g = estimate_hout_segment_terms(arch, blk=hout.BLK, experts=str(a.experts))
    arch.offload_vram_headroom_bytes = hout_offload_vram_headroom_bytes(
        hout_acc_bytes=_hout_acc_b, max_gram_dim=_max_g,
    )
    ids = torch.load(a.ids, map_location="cpu")
    text = json.loads(Path(a.text_json).read_text())
    from fitq.convert.sources import load_valid_mask
    kl_mask = None
    if a.kl_mask == "auto":
        kl_mask, _kl_src = hout._load_or_infer_kl_mask(a.text_dir, ids, model_dir=a.model)
    valid_mask = load_valid_mask(a.text_dir, ids, text) if a.text_dir is not None else None
    if valid_mask is not None and bool(valid_mask.all().item()):
        valid_mask = None
    log = lambda m: print(m, flush=True)
    chunk, cdir = hout.chunk_plan(a, arch, int(ids.shape[0]), int(ids.shape[1]), log)
    seg = hout.segment_plan(a, arch, chunk, int(ids.shape[0]), log)
    try:
        hout.build(arch, ids, Path(a.out), seed=a.seed, text=text, work_dir=Path(a.work), budget_min=a.budget_min,
                   log=log, labels=a.hout_labels, experts=a.experts, sums=a.sums,
                   row_chunk=chunk, chunk_dir=cdir, segment=seg, kl_mask=kl_mask, width_map=a.width_map,
                   valid_mask=valid_mask)
    except hout.Budget:
        sys.exit(3)
    if fp32_ieee(set_=False) != precision:
        sys.exit("hout_run: fp32 precision settings changed during the statistics build")


if __name__ == "__main__":
    main()
