<h1 align="center">FITQ — Fewest-Instruction Trellis Quantization</h1>

<p align="center">
  <sub>by <a href="https://x.com/Morrowmake">Morrowmake</a></sub>
  <br>
  <sub><b>Smaller. Faster. Sharper. Everywhere.</b></sub>
  <br><br>
  <a href="https://x.com/Morrowmake" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Follow%20on%20X-@Morrowmake-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow @Morrowmake on X" height="28" /></a>
  <a href="FORMAT.md"><img src="https://img.shields.io/badge/FITQ%20Spec-v1%20(CC%20BY%204.0)-D97706?style=for-the-badge" alt="FITQ Specification v1 (CC BY 4.0)" height="28" /></a>
</p>

<p align="center">
  <img src=".github/fitq-hero.webp" alt="FITQ — Fewest-Instruction Trellis Quantization" width="100%" />
</p>

**FITQ** is an open, engine-agnostic, hardware-portable weight format for large dense and Mixture-of-Experts (MoE) language models. One `.fitq` file is designed to run natively across modern GPUs and unified-memory accelerators — built from first principles so any inference engine and any vendor's 8-bit integer matrix units can push both single-user decode and long-context prefill right up to silicon rooflines.

This repository contains the complete **FITQ** format specification, normative C99 reference decoder and test-vector checker, independent Python + NumPy reader, binary conformance vectors, **and the open-source FITQ converter (`fitq` Python package + multi-arch CUDA trellis encoders)** for quantizing dense and MoE Hugging Face models into `.fitq` checkpoints.

> **Early-format note:** FITQ is brand new. Our first-generation inference kernels (launching first in TensorFold) have only been hardware-tested and tuned on **NVIDIA Ampere (`sm_80` / `sm_86`)** so far. Newer NVIDIA architectures (`sm_89`–`sm_120`) and **Apple Silicon (`Metal`)** are early/experimental and not yet hardware-tuned, and **AMD, Intel, Vulkan, and fast CPU** inference backends do not exist yet. The CUDA **converter** requires NVIDIA Ampere or newer (`sm_80+`). See [Current Implementation Status](#current-implementation-status) below.

---

## Why FITQ?

Scalar quantization formats (like GGUF K-quants, GPTQ, or AWQ) are fast to unpack, but leave significant model quality on the table below 4 bits per weight. Trellis quantization preserves far more accuracy per bit, yet existing trellis formats pay a heavy runtime tax: high per-weight decode instruction counts or shared-memory lookup tables that stall ALUs, exhaust registers, and bottleneck high-bandwidth GPUs or Apple Silicon.

FITQ was designed to remove that tradeoff by compounding four format-level advantages:

1. **Fast, branchless, lookup-table-free unpacking (`~0.97` ops/weight at 3-bit, `~1–2` ops across `2–6` bits):**
   Every FITQ trellis code (`t2`–`t6`) decodes 4 weights per step using only 32-bit integer arithmetic — zero lookup tables, zero shared-memory bank conflicts, and no vendor-specific unpack instructions (compare `5.26` ops/weight in EXL3). Decode instructions hide cleanly behind memory loads, keeping single-stream weight reads at or near the memory-bandwidth roofline even on HBM GPUs and modern high-bandwidth Apple Silicon.
2. **Direct `INT8` output (`2×` matrix-unit compute across every major GPU vendor, virtually lossless vs. `BF16`):**
   Instead of dequantizing weights back to `FP16`/`BF16`, FITQ unpacks straight into packed `INT8` ready for native 8-bit integer matrix multiplication — where NVIDIA Tensor Cores (`mma.sync`), Apple Silicon `Metal 4` matrix units, AMD RDNA 4 / CDNA (`WMMA` / `MFMA`, e.g. `Radeon AI PRO R9700`: `383` INT8 TOPS vs `191` FP16 TFLOPS), and Intel `Xe2` (`XMX`, e.g. `Arc Pro B70`: `367` INT8 TOPS vs `183.5` FP16 TFLOPS) all deliver **2× higher throughput** than `FP16`/`BF16`. Because FITQ applies Hadamard rotations to spread outlier channels evenly across every vector, `INT8` matrix math is virtually lossless compared to `BF16` — directly doubling matrix compute headroom on prefill, multi-user concurrency, and speculative verify batches without giving up quality (see [Current Implementation Status](#current-implementation-status) for which backends exist today).
3. **Fine-grained mixed precision (`2.0–6.0 bpw` + `plain8` / `int8row` / `exact`):**
   Every linear layer and individual MoE expert can be stored at the exact bit-width its sensitivity warrants (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`, or `plain8`), with Hadamard rotations baked cleanly into the format. Because single-user token generation is memory-bandwidth bound — each token must stream the active weights out of VRAM — matching quality at fewer bits per weight directly increases decode speed while freeing VRAM for longer context windows and more concurrent streams.
4. **Self-verifying, portable model folders with generic speculative drafters:**
   Every `.fitq` file carries per-tensor SHA-256 digests, a provenance-independent `weights_sha256`, a whole-header signature, and integrity checks over byte-exact copies of `config.json`, tokenizer files, and `LICENSE`. Companion speculative drafters pair generically by `(model_type, config_sha256)`, so a single standalone drafter works across every quantization size of the same base model.

<p align="center">
  <img src=".github/fitq-why-fast.webp" alt="Why FITQ Is Fast — 5.4x fewer decode ops, direct INT8" width="100%" />
</p>

---

## Format Performance Ceiling (vs. EXL3 & FP16 Trellis Formats)

FITQ's primary performance comparator is **EXL3 and other `FP16`-output trellis quantization formats**. Independent of today's early first-generation kernels, FITQ's `~5.4×` lower unpack instruction count and direct `INT8` output raise the format-level ceiling across **prefill, high-concurrency multi-user decode, speculative verify batches, and single-user decode** (calculated from published chip specs and `sm_80` SASS counts):

<p align="center">
  <img src=".github/fitq-ceiling.webp" alt="FITQ Format Performance Ceiling vs EXL3 and FP16 trellis formats across NVIDIA, AMD, Intel, and Apple Silicon" width="100%" />
</p>

| Hardware Class | Format Ceiling Advantage vs `EXL3` / `FP16` Trellis Formats | Underlying Silicon Math |
|---|---|---|
| **Desktop GPUs (NVIDIA, AMD, Intel)** | **`2.0×`** prefill, multi-user concurrency & speculative decode matrix-compute ceiling | Direct `INT8` matrix units vs `FP16` trellis dequant: `RTX 4090` (`660` vs `330`), `RTX 3090` (`284` vs `142`), AMD `Radeon AI PRO R9700` (`383` vs `191`), Intel `Arc Pro B70` (`367` vs `183.5` INT8 TOPS vs FP16 TFLOPS); `1u` decode stays bandwidth-bound where tighter bits/weight cuts VRAM reads |
| **High-Bandwidth HBM GPUs (`CMP 170HX` / `A100`)** | **`1.63×–2.18×`** higher 3-bit single-stream decode ceiling + **`2.0×`** prefill & multi-user decode matrix peak | `sm_80` SASS decode roofline (`1.55` vs `5.83` total ops/wt): FITQ saturates **`100%` of HBM** while `EXL3` stalls on ALU at **`46%`** (`CMP 170HX`, `180 W`) and **`62%`** (`A100 80 GB`), while high-concurrency & speculative verify batches also gain **`2.0×`** `INT8` Tensor Core headroom |
| **Apple Silicon (`M5 Max` / `M5 Ultra`, `Metal 4`)** | **`~2.0×`** prefill & multi-user decode `INT8` matrix peak + full **`1,228 GB/s`** 3-bit single-user decode headroom | `< 1` unpack op/weight stays well inside the `~4.85` lane-ops/weight ALU budget at `1,228 GB/s`, where `~5+` ops/weight `FP16` trellis formats hit an ALU wall |

*(These are theoretical format ceilings, not measured performance on every chip — see [Current Implementation Status](#current-implementation-status) below for which backends are hardware-tested today.)*

---

## Proven Results (No Fine-Tuning)

Evaluated head-to-head against published baselines by forward KL divergence against exact `BF16` references, strictly external one-shot validation (`240` external documents), and live execution benchmarks:

<p align="center">
  <img src=".github/fitq-quality.webp" alt="FITQ Quality Head-to-Head vs EXL3 and TFQ3" width="100%" />
</p>

- **`Qwen3.8-Flash-Next` (`114.09 GB` vs `EXL3` at `114.19 GB` — equal disk size):**
  `-15.8%` lower overall forward KL across `7 / 7` domain types and `-16.2%` overall (`-19.0%` per-document average) across `6 / 6` external domains (`182 / 240` item wins, `-38.2%` fewer high-confidence token flips at `p ≥ 0.90`), while hitting `81.10%` on `MBPP+`, `80.41%` on `BFCL v3` (`+0.59 pp` over BF16), and `90.66%` on `GPQA Diamond 64K`.
- **`Inkling-2-Mini` (`15.90 GB` vs `TFQ3` at `16.76 GB` — `5.1%` smaller):**
  `-26.9%` lower overall forward KL across `6 / 6` open domains and `-14.7%` across `6 / 6` external domains (`217 / 240` wins, `98.40%` top-1 agreement), ranking #1 on both `MBPP+` (`75.75%`) and `BFCL v3` (`78.05`).

Full benchmark receipts, model cards, and serving recipes (launching first on TensorFold) are published alongside this release — follow [@Morrowmake](https://x.com/Morrowmake) for updates and new model drops.

---

## Current Implementation Status

Because **FITQ** is a brand-new format, runtime coverage is still early: most inference kernels are only lightly tuned or untested on hardware, and several hardware backends do not exist yet.

| Target / Component | Status | Notes |
|---|---|---|
| **FITQ Converter (`fitq plan \| quantize \| self-calib \| eval \| eval-compare \| drafter \| verify`)** | **Released & tested** | Open-source Apache-2.0 Python package with NVIDIA CUDA (`sm_80+`: Ampere, Ada, Hopper, Blackwell), Apple Silicon Metal (`MPS`, `pip install -e ".[mps]"`), and AMD ROCm / HIP (`RDNA3` / `RDNA4` Wave32) trellis encoders, streamed layer-by-layer conversion, single-pass exact FP64 reverse Cholesky + lower-triangle Triton SYRK, multi-GPU sharding, automatic `mmap` expert offload, worst-domain sensitivity-aware per-expert bit allocation (`--quality max`), single-document calibration packing (`--pack-mode single-doc` default), on-policy self-calibration (`fitq self-calib`), held-out Forward/Reverse KL + paired statistical comparison (`fitq eval` / `fitq eval-compare`), and automatic generic Hugging Face dense & MoE model support. |
| **Normative C99 decoder (`FORMAT.md`) & Python reader (`reader2/`)** | **Tested** | `19 / 19` spec vectors and `3 / 3` golden `.fitq` files pass (`check_spec.py --plant-fault` fails loudly). Correctness references only, not fast inference kernels. |
| **NVIDIA CUDA — Ampere (`sm_80` / `sm_86`, e.g. `CMP 170HX`, `RTX 3090`, `A100`)** | **Hardware-tested & tuned (early)** | First-generation kernels in TensorFold; verified by contract tests, sanitizers, and live serving benchmarks, with substantial optimization headroom still ahead. |
| **NVIDIA CUDA — Ada / Hopper / Blackwell (`sm_89` / `sm_90` / `sm_120`)** | **Compiled only (untested on hardware)** | Release binaries emit SASS via the Ampere `mma.sync` path and should run, but have not been hardware-tested or tuned for Ada, Hopper (`WGMMA`/TMA), or Blackwell yet. |
| **Apple Silicon (`Metal`)** | **Converter released · Serving experimental** | Bit-exact Metal trellis **converter** (`pip install -e ".[mps]"`) shipped in `v1.0.3`. Serving Metal shaders compile cleanly and earlier `M4` kernel checks passed, but the serving backend is not yet end-to-end tuned. |
| **AMD (`ROCm` / RDNA 3–4 / CDNA), Intel (`SYCL` / `Xe2`), Vulkan, fast CPU (`AVX-512` / `NEON`)** | **ROCm Wave32 converter shipped · Serving not yet implemented** | AMD ROCm / HIP Wave32 (`RDNA3`/`RDNA4`) **converter** backend shipped in `v1.0.4` (CDNA Wave64 explicitly refused). No AMD/Intel/Vulkan/CPU inference kernels exist yet — contributions and third-party engine ports are very welcome. |

---

## Format at a Glance

- **Container:** 16-byte little-endian prefix (`FITQ` magic, container `version = 1`, header length), followed by a 64-byte-aligned canonical JSON header and 64-byte-aligned tensor payloads.
- **Six storage kinds:**
  - `packed` — Hadamard-rotated trellis-coded linear matrices (`t2`–`t6`)
  - `packedrow` — row-wise trellis-coded lookup tables (`t2`–`t6`, row width divisible by 32)
  - `plain8` — Hadamard-rotated 8-bit linear matrices
  - `int8row` — 8-bit per-row lookup tables (embeddings, n-gram tables, 2D vision projections)
  - `exact` — unmodified tensors in original dtype (norms, routers, small gates)
  - `signs` — packed ±1 sign vectors for input and output Hadamard rotations
- **Seven trellis code types:** `t2` (`2.0 bpw`), `t2p5` (`2.5 bpw`), `t3` (`3.0 bpw`), `t3p5` (`3.5 bpw`), `t4` (`4.0 bpw`), `t5` (`5.0 bpw`), and `t6` (`6.0 bpw`) — all decoding 4 `INT8` weights per step using only 32-bit integer arithmetic.
- **Model folders:** A converted model is a folder holding a single `*.fitq` file (such as `model.fitq` or a publisher-named file like `<Model>-FITQ-<bpw>bpw-<Publisher>.fitq`) alongside verified copies of `config.json`, tokenizer files, `fitq_stats.json`, and `LICENSE`. Folders with multiple `.fitq` files are refused cleanly.

---

## Repository Contents

| Path | Description |
|---|---|
| [`fitq/`](fitq/) | Open-source FITQ Python package (`fitq plan`, `fitq quantize`, `fitq self-calib`, `fitq eval`, `fitq eval-compare`, `fitq drafter`, `fitq verify`), CUDA trellis encoders (`t2`–`t6`), two-sided input/output sensitivity statistics (`H_in`/`H_out`), sensitivity-based bit allocator, and model profiles |
| [`docs/CONVERTING.md`](docs/CONVERTING.md) | End-to-end converter guide: quality tiers, calibration text, held-out `fitq eval`, hardware requirements, and adding new model architectures |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Repository map, 2-file model plugin guide (`@register_family`, `@register_router`), source-format registry, and test checklist |
| [`pyproject.toml`](pyproject.toml) | Python package metadata (`pip install -e ".[cuda]"`) |
| [`FORMAT.md`](FORMAT.md) | Complete FITQ binary container specification, storage kinds, seven trellis code types (`t2`–`t6`), normative C99 reference decoder, and 19 test vectors |
| [`check_spec.py`](check_spec.py) | Extracts and compiles the C99 decoder from `FORMAT.md` (`-std=c99 -O2 -Wall -Wextra -Werror`) and verifies all 19 test vectors, invariants, and fault controls |
| [`reader2/`](reader2/) | Independent Python 3 + NumPy reader written directly from `FORMAT.md` |
| [`vectors/`](vectors/) | Binary `.fitq` conformance files (`rows.fitq`, `ends.fitq`, `drafter.fitq`) and `EXPECTED.json` |
| [`tests/`](tests/) | Spec, format, allocator, and CUDA kernel bit-exactness test suite |
| [`LICENSE`](LICENSE) | Apache-2.0 licence for code and scripts (`Copyright 2026 Morrowmake`) |
| [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) | CC BY 4.0 licence for `FORMAT.md` and test vectors |
| [`NOTICE`](NOTICE) | Apache-2.0 attribution and third-party software/dataset notices |
| [`CITATION.cff`](CITATION.cff) | Machine-readable software citation metadata |

---

## Quantizing Your Own Models (`fitq` Converter)

Requirements for GPU conversion: Python 3.10+ with either:
- **NVIDIA CUDA (Linux):** CUDA toolkit (`nvcc`) and an Ampere or newer GPU (`sm_80+`: RTX 30/40/50 series, CMP 170HX, A100, H100, B200).
- **AMD ROCm / HIP (Linux):** ROCm toolkit (`hipcc`) with a PyTorch ROCm build on a Wave32 GPU (`RDNA3` / `RDNA4`; CDNA Wave64 GPUs are not supported and are refused explicitly).
- **Apple Silicon (macOS):** Metal (`MPS`) via `pip install -e ".[mps]"`.

Encoder kernels JIT-compile automatically on first run into `~/.cache/fitq/torch_ext`.

### Install

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq
pip install -e ".[cuda]"   # NVIDIA CUDA or AMD ROCm/HIP (with ROCm PyTorch)
# or on Apple Silicon:
# pip install -e ".[mps]"
```

*(For CPU-only planning, verification, and container reading without PyTorch/CUDA: `pip install -e .`)*

> **Optional (hybrid linear-attention / DeltaNet / Mamba models):** Conversion works out of the box via PyTorch's reference fallback,
> but installing fast Triton/CUDA kernels significantly speeds up linear-attention/SSM layers during `H_out`, sensitivity probing, and activation capture:
> `pip install flash-linear-attention causal-conv1d`
>
> **ROCm:** install `flash-linear-attention` without dependencies so pip cannot replace the ROCm PyTorch wheel:
> `pip install --no-deps flash-linear-attention fla-core einops` (verified on RX 7800 XT / `gfx1101`, ROCm 7.2, Triton 3.8, `fla` 0.6.1 on Qwen4's GatedDeltaNet block: ~1.9× faster bf16 forward+backward at half the memory; `causal-conv1d` is CUDA-only).

### 1. Plan size, VRAM, KV cache, and bit breakdown (no GPU needed)

```bash
# Preview a 4.0 bpw mixed-precision plan (local dir or Hugging Face repo ID)
fitq plan --model Qwen/Qwen3-8B --bpw 4.0

# Or target your exact GPU VRAM + context window (shows a context menu if --context is omitted)
fitq plan --model Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --context 32k
```

### 2. Quantize a model end-to-end

```bash
# Quick start: 4.0 bpw at default maximum quality using the bundled offline 7-domain calibration corpus
fitq quantize --model Qwen/Qwen3-8B --bpw 4.0 --out ./Qwen3-8B-FITQ-4.0bpw

# Fit a specific VRAM budget + context length with custom calibration data
fitq quantize \
  --model /path/to/My-MoE-Model \
  --text ./calib.jsonl \
  --vram 24G --cards 1 --context 64k \
  --out ./My-MoE-FITQ

# Multi-GPU MoE quantization with weighted domains (uses --quality max by default: 32-row KL sensitivity + clean routing pass + 2x effort)
fitq quantize \
  --model /path/to/My-MoE-Model \
  --text code=./code.jsonl --text chat=./chat.jsonl \
  --bpw 3.9 \
  --gpus auto \
  --out ./My-MoE-FITQ-3.9bpw
```

Key options:
- **Sizing targets (pick one):** `--bpw B` (average trunk bits/weight), `--target-gb G` (on-disk GB cap), `--vram SIZE --context TOK [--cards N] [--parallel {tp,pp}]` (GPU VRAM + KV budget, including comma-separated asymmetric per-card `--vram` like `--vram 32G,24G` for pipeline-parallel planning), or `--bits {2,2.5,3,3.5,4,5,6}` (uniform width).
- **Quality tiers (`--quality`):** **`max` *(default)*** — runs a fast `32`-row worst-domain KL sensitivity probe (`0.3 × max + 0.7 × mean` across domains) paired with an automatic adaptive MoE routing pass (`--route-rows auto`) for per-layer and per-expert bit allocation, two-sided `H_in` + `H_out` Hessians, and `--effort 2x` on unpinned trellis codes (override explicitly with `--effort 1x` if desired; omitting `--quality` with fixed `--bits` or `--width-map` resolves cleanly to fixed-width two-sided Hessians + `2x` effort without a sensitivity scan). Opt down for quicker runs with **`--quality standard`** (two-sided `H_in` + `H_out`, `1x` effort, no sensitivity scan) or **`--quality fast`** (one-sided `H_in` only, `1x` effort).
- **Fast exact Hessian math:** uses single-pass exact FP64 reverse Cholesky (`FITQ_HINV_MODE=auto|fp64|stock`, `~2×` faster than 3-pass Cholesky) and exact IEEE FP32 lower-triangle Triton SYRK (`FITQ_SYRK=auto|triton|torch`) automatically when available for faster quantization with zero precision loss.
- **Calibration text & packing (`--text`, repeatable; `--pack-mode single-doc` default):** accepts `.jsonl`, `.jsonl.gz`, `.txt`, `.txt.gz`, a directory of text files, `category=file.jsonl`, or `hf:<dataset>[:<subset>]` (preserving `messages`, native OpenAI `tools`/`tool_calls`, `sub_lang` round-robin stratification, and reasoning fields, with `--preserve-thinking` available to control reasoning rendering). Defaults to **`--pack-mode single-doc`** (one document per row, right-padded and cleanly attention-masked with zero cross-document seam contamination; pass `--pack-mode pack` for faster stitched packing, or `--seq-len auto` / `--sensitivity-max-tokens auto` to auto-expand for sparse-attention models). If `--text` is omitted, uses the **bundled offline v4 7-domain calibration corpus** (`6,947` permissive-license records across `7` domains and `21` sub-domains: `agentic` `20%`, `code` `16%`, `chat` `15%`, `multilingual` `14%`, `stem` `13%`, `long_context` `12%`, and `structured` `10%`, with automatic MoE coverage sizing). When a custom `--text` (such as a `600`-prompt `fitq self-calib` output) is supplied on a MoE model and has fewer rows than base + automatic coverage, FITQ keeps **100% of base rows** (`H_out`, sensitivity, dense `H_in`) from your `--text` and automatically tops up only the missing extra MoE coverage rows from bundled `default_calib` (deduplicated against `--text`, with a clear log notice; pass `--no-coverage-pad` to require all rows from `--text`).
- **Storage, role constraints & special blocks:** `--embedding int8row|exact` (`int8row` default, or `exact` to keep token embeddings uncompressed), `--table int8row|t4|t6|exact` (host-side lookup table width, `int8row` default), `--role-widths ROLE=CODES,...` (constrain allowed FITQ codes per tensor role on `fitq plan` / `fitq quantize`), `--vision int8|exact|omit` (`int8` default), `--mtp keep|omit` (`keep` default).
- **Resumable & memory-bounded:** every stage checkpoints atomically into `<out>.work`; re-running the exact same command resumes where it left off and deletes `<out>.work` automatically once `fitq verify` passes (pass `--keep-work` to retain scratch artifacts, or `--low-disk` on tight storage to delete each `work/layers/*.pt` checkpoint right after copying it into `model.fitq` at the cost of disabling crash-resume during final assembly). For giant MoE layers whose routed experts exceed GPU VRAM, `--offload-experts auto` *(default)* automatically streams memory-mapped expert chunks (`--expert-source auto|mmap|copy`, `--offload-expert-chunk N`) from host RAM with zero overhead when layers fit on GPU.
- **Supported architectures:** standard Hugging Face dense and MoE CausalLM models (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `qwen4_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `olmoe`, `deepseek_v3`, `inkling2_loop`, `glm5_next`, etc.) work out of the box, alongside dedicated plugins for **`Tencent Hy4-Flash`** (`hy_v4_flash`), **`Amazon-FMR/Ergo`** (`ergo`: BF16 / MXFP8 / MXFP4), and **`DeepSeek-V4.1-Flash`** (`deepseek_v41`: FP8 `[32,32]` + FP4 experts, shared KV/indexer, Engram host-RAM n-gram tables, 4-stream hyper-connections — verified on real HF headers and synthetic GPU checkpoints). Pass `--trust-remote-code` for checkpoints with custom Hub modeling code, or see [`CONTRIBUTING.md`](CONTRIBUTING.md) to add a new model plugin in 1–2 files.

### 3. Optional: generate on-policy self-calibration data (`fitq self-calib`)

> **Important — UNQUANTIZED original model only:** Always point `fitq self-calib` at the **UNQUANTIZED original model (`BF16` / `FP16`)** served with its **model-card sampling settings** (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`) — **never** a quantized checkpoint. Generating calibration text from a quantized model bakes quantization drift into the Hessian statistics.

```bash
# Generate an on-policy 7-domain corpus from an OpenAI-compatible server running the unquantized BF16/FP16 model
# (uses the bundled leak-disjoint 2,091-prompt seed bank across 7 domains and 19 sub-domains;
#  enforces >=95% natural-EOS, --max-think-chars, and loop/empty gates with spare-seed backfill,
#  blends 35% sub-domain-balanced external anchors by default, forces thinking OFF on multilingual
#  prompts, caps general-chat thinking <=15%, and supports --resume)
fitq self-calib \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --temperature 0.7 --top-p 0.8 --top-k 20 \
  --out ./my_self_calib.jsonl.gz

# Feed directly into fitq quantize (defaults to --quality max and --pack-mode single-doc;
# on MoE models, any shortfall in extra coverage rows is padded automatically from bundled default_calib)
fitq quantize --model Qwen/Qwen3-8B --text ./my_self_calib.jsonl.gz --bpw 4.0 --out ./Qwen3-8B-FITQ-4.0bpw
```

Key flags:
- `--preset fast|standard|large`: **`standard` *(default when neither `--preset` nor `--count` is given)*** = **`600`** prompts (dense models & `<= 256`-expert MoEs), `fast` = **`300`** prompts (quick / dense models), `large` = **`1200`** prompts (`512+`-expert MoEs); legacy aliases `max` (`600`) and `moe` (`1200`) are also accepted, or pass an explicit `--count N` (cannot be combined with `--preset`).
- `--concurrency`, `--max-tokens`, `--max-think-chars` (default `4800` ≈ `1,200` tokens; `0` disables), `--thinking-mix` (default `0,0,50,50` = `low:50,off:50`; also supports e.g. `10,15,25,50` or `on:50,off:50`; pass `--no-thinking-toggle` for single-mode non-reasoning models), `--external-anchor` (default `0.35`, with per-domain sub-domain water-filling), `--turns 1|2` (`1` default), `--resume`, `--allow-partial`, and `--prompts` for a custom prompt file.

### 4. Verify integrity, measure held-out quality & convert a drafter

```bash
# Verify header signature, per-tensor SHA-256 digests, finite scales, and multi-GPU tensor-parallel alignment
fitq verify ./Qwen3-8B-FITQ-4.0bpw

# Measure Forward & Reverse KL divergence, equal-row macro averages, top-1/top-5 agreement, perplexity,
# and Teacher BF16 noise floor (unpacked single docs with assistant-only masking on chats;
#  omitting --text runs the bundled strictly disjoint v4 7-domain dual-pass eval:
#  72 rows @ 4K across 6 pure-4K domains + 12 rows @ 16K across long_context [84 rows total] default,
#  or --preset full [340 @ 4K + 80 @ 16K = 420 rows, 20/sub-domain across all 21 sub-domains];
#  pass --gpus auto to shard rows bit-exactly across multiple GPUs, --sim-tp N to simulate TP=N A8 serving,
#  --no-long to skip the 16K pass, or --no-teacher-noise to skip the BF16 floor)
fitq eval \
  --orig Qwen/Qwen3-8B \
  --quant ./Qwen3-8B-FITQ-4.0bpw \
  --gpus auto \
  --out ./eval_report.json

# Run paired statistical comparison (paired bootstrap CIs + Wilcoxon signed-rank test on per-row KL)
fitq eval-compare ./eval_a.json ./eval_b.json

# Convert a standalone speculative drafter (defaults to unrotated plain8; pairs generically across quant tiers)
fitq drafter --model /path/to/DFlash2 --target ./Qwen3-8B-FITQ-4.0bpw --out ./DFlash2-FITQ

# Extract and quantize a built-in MoE/MLA drafter prefix (e.g. DeepSeek-V4.1 mtp.* DSpark) with TP-safe rotations
fitq drafter --model /path/to/Base-Model --prefix mtp. --target ./Base-Model-FITQ --out ./drafter.fitq --linear t4 --tp-safe 4
```

For full guidance on quality tiers, calibration corpora, hardware requirements, and converting unfamiliar or newly released architectures, see [`docs/CONVERTING.md`](docs/CONVERTING.md).

---

## Format Spec & Conformance Checks (CPU Only)

Requirements: Python 3.10+, a C99 compiler (`cc`), and `numpy` (for `reader2`).

### 1. Verify the C99 reference decoder and all 19 spec vectors

```bash
python3 check_spec.py FORMAT.md
```

Verify that a planted 1-bit corruption fails loudly (exits non-zero):

```bash
python3 check_spec.py --plant-fault FORMAT.md
```

### 2. Verify with the independent Python + NumPy reader

```bash
python3 reader2/fitq_golden.py --vectors FORMAT.md
python3 reader2/fitq_golden.py --check vectors/EXPECTED.json
```

Inspect any `.fitq` file or model folder directly:

```bash
python3 reader2/fitq_read.py vectors/rows.fitq --list
```

---

## Implementing FITQ in Your Engine

Everything an inference engine needs to load, verify, and decode FITQ files is self-contained in [`FORMAT.md`](FORMAT.md):

1. Parse the 16-byte prefix and canonical JSON header (`FORMAT.md` §3–§4) and verify `meta.signature`, `meta.source_files`, and per-tensor payload digests.
2. Implement the two small integer decoder families (`t2`–`t3` and `t3p5`–`t6`, `FORMAT.md` §6) against the 19 normative C99 vectors via `check_spec.py`.
3. Validate end-to-end tensor reconstruction (including Hadamard unrotation, `plain8`, `int8row`, `packedrow`, and generic drafter pairing) against `vectors/EXPECTED.json`.

FITQ is completely engine-agnostic — nothing in the container format, header schema, or trellis decoders depends on any specific runtime. Our Day-1 serving recipes (targeting TensorFold, with early CUDA and Apple Silicon Metal kernels) are live alongside this repository, and additional engine integrations (`llama.cpp`, `vLLM`, `SGLang`, `MLX`, and others) are welcome.

---

## Licences

- **Specification (`FORMAT.md`) and test vectors (`vectors/`):** Creative Commons Attribution 4.0 International ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)), `Copyright 2026 Morrowmake`.
- **Converter package (`fitq/` code and CUDA encoders), reference C99 decoder, `check_spec.py`, and `reader2/`:** Apache License 2.0 ([`LICENSE`](LICENSE)), `Copyright 2026 Morrowmake`.
- **Bundled default corpora & prompt seed bank (`fitq/text/*.jsonl.gz`):** Third-party open datasets under their respective upstream permissive licenses (`Apache-2.0`, `CC-BY-4.0`, `ODC-BY-1.0`, and `MIT`/`BSD`/`ISC`). See [`fitq/text/NOTICE.md`](fitq/text/NOTICE.md) for full provenance, attribution notices, and license terms.

### Attribution & Citing

If you redistribute, adapt, or port FITQ codebooks, quantization methods, or encoder/decoder implementations, please retain the attribution in [`NOTICE`](NOTICE) (per Apache-2.0 §4(d)) and [`CITATION.cff`](CITATION.cff):

> `Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.`

---

## Special Thanks

Developing and validating **FITQ** required a huge amount of GPU time across real hardware. A sincere thank you to [@iotapi322](https://x.com/iotapi322), [@CarlSandburg19](https://x.com/CarlSandburg19), [@blockshieldcom](https://x.com/blockshieldcom), [@ashxhart](https://x.com/ashxhart) and [@MiguelCamba](https://x.com/MiguelCamba) for generously letting us use their machines throughout development — this format genuinely would not have been possible without them.

Thank you as well to our open-source contributors — including [@jeberly](https://github.com/jeberly) (bot.dev Labs, `#12` Apple Silicon Metal MPS encoder & `#18` CUDA encoders), [@0xSandberg](https://github.com/0xSandberg) (`#20` memory-mapped expert loading & `#31` sensitivity sweep `_AttnMemo` VRAM release), [@GGZ14](https://github.com/GGZ14) (`#22` AMD ROCm/HIP backend, `#23` `--role-widths`, `#24` `--table`, `#25` `--sim-tp`, `#27` PLE/stream RAM budgeting & RO `mmap`), [@needmorevram](https://github.com/needmorevram) (`#13`/`#14` 16 GiB GPU fixes & `#15` Tencent Hy4-Flash model family), [@tpurtell](https://github.com/tpurtell) (`#32` Blackwell `sm_120`/`sm_121` accelerated fused SyAv `t2`/`t3` encoders), [@MiaAI-Lab](https://github.com/MiaAI-Lab) (`#33` batched FP64 Cholesky inverse across lockstep jobs), [@radbrad86](https://github.com/radbrad86) (`#21` `transformers>=5.27` & Qwen4 `reasoning_effort` fixes, `#28` conv1d seam masking & thinking/context controls), [@caseylamm](https://github.com/caseylamm) (`#5` asymmetric per-card `--vram` & PP stage planning), [@mattbelli](https://github.com/mattbelli), and [@shanedertrain](https://github.com/shanedertrain) — for their kernel, memory, hardware, and compatibility contributions (full details in [`NOTICE`](NOTICE) and [`CHANGELOG.md`](CHANGELOG.md)).
