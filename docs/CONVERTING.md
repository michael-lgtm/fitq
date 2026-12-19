# FITQ Converter — End-to-End User Guide

This guide explains how the **FITQ** converter works from start to finish in plain English, and walks through every common conversion scenario — from a quick 5-minute test on a small dense model to a multi-GPU, sensitivity-guided conversion of a large Mixture-of-Experts (MoE) model or a brand-new architecture.

---

## 1. How FITQ Conversion Works (No Background Needed)

### What goes in, what comes out
- **Input:** A standard Hugging Face model (either a local folder with `config.json` + `.safetensors` weights, or a Hugging Face Hub repo ID like `Qwen/Qwen3-8B`), plus calibration text.
- **Output:** A self-contained FITQ model folder containing:
  - `model.fitq` — the single compressed weight file (with built-in SHA-256 integrity hashes for every tensor)
  - `model.fitq.sha256` — whole-file checksum sidecar
  - `fitq_stats.json` — per-tensor compression summary and provenance metadata
  - Byte-exact copies of `config.json`, tokenizer files, chat template, and `LICENSE` (integrity-checked against the `.fitq` header on load)

### Why FITQ preserves quality at low bit-widths
Instead of rounding each weight independently on a coarse grid, the converter combines four techniques automatically:
1. **Hadamard rotations:** Before quantizing a weight matrix, FITQ rotates its rows and columns with randomized Hadamard transforms. This spreads outlier channels evenly across the matrix so extreme weights don't destroy precision for the rest of the row.
2. **Trellis coding (`t2`–`t6`):** Weights are packed in `16×16` tiles using 7 lookup-table-free trellis codes (`2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0` bits per weight) that decode directly to `INT8` for fast inference.
3. **Calibration-guided error feedback (block LDLQ with `H_in` and `H_out`):** Real text is run through the unquantized model to measure which directions in every weight matrix matter most:
   - **`H_in` (input activations):** measures which *input* channels to a layer are most active during real text. Using only `H_in` is called **one-sided** rounding (`--quality fast`).
   - **`H_out` (output sensitivity, computed via a backward pass):** measures which *output* channels of a layer have the biggest impact on the model's final next-token predictions. Using both `H_in` and `H_out` is called **two-sided** rounding (`--quality standard` and `max`) — slower to prepare, noticeably sharper quality.
   - **LDLQ (block error feedback):** like GPTQ, after quantizing each 16-column block of weights, FITQ adjusts the remaining unquantized columns to cancel out the rounding error along those high-importance directions.
4. **Mixed precision:** Sensitive layers (first/last layers, attention projections, shared experts, `lm_head`, embeddings) automatically receive more bits (`t5`, `t6`, `plain8`, `int8row`, or `exact`), while bulk MLP or less-sensitive routed experts use tighter codes (`t3`, `t3p5`, `t4`).

### Why you don't need huge VRAM to convert a huge model
The converter streams **one decoder layer on GPU at a time**. Calibration activations are saved on host disk between layers, so a `70B` dense model or a `200B+` MoE model can be quantized on a single `24–48 GB` GPU (or faster across multiple GPUs with `--gpus auto`).

### The 7 CLI Commands at a Glance

| Command | GPU needed? | Purpose |
|---|---:|---|
| `fitq plan` | No | Inspect a model's headers and preview exact file size, per-GPU VRAM, KV cache headroom, and bit breakdown in seconds. |
| `fitq self-calib` | Optional (API) | Generate on-policy 7-domain calibration corpora from an OpenAI-compatible server running the unquantized original model. |
| `fitq quantize` | Yes (CUDA / ROCm Wave32 / Apple MPS) | Run the full pipeline: ingest text → plan bit map → (optional) measure sensitivity → compute statistics → quantize → assemble & verify `model.fitq`. |
| `fitq verify` | No | Independently verify header signature, `meta.source_files`, every tensor SHA-256, finite FP16 scales, and tensor-parallel (`--tp`) alignment. |
| `fitq eval` | Recommended | Compare your quantized `.fitq` checkpoint against the original BF16 model on held-out text (forward/reverse KL, top-1/top-5 match, high-confidence flips, perplexity, BF16 floor). |
| `fitq eval-compare` | No | Run paired statistical comparisons (paired bootstrap CIs + Wilcoxon signed-rank test) between two `fitq eval` JSON reports. |
| `fitq drafter` | Optional | Convert a standalone speculative drafter (e.g. DFlash2) that pairs generically with any FITQ bit-width of the same base model. |

---

## 2. Installation & Hardware Requirements

### Install

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq

# Full GPU converter (Linux + NVIDIA sm_80+ CUDA, or AMD ROCm/HIP Wave32 with ROCm PyTorch)
pip install -e ".[cuda]"

# Apple Silicon macOS (bit-exact Metal MPS trellis encoder)
pip install -e ".[mps]"

# Or CPU-only (fitq plan, fitq verify, reader2, spec checks — no PyTorch/GPU required)
pip install -e .
```

> **First-run encoder compile:** On the first GPU conversion, FITQ automatically JIT-compiles its CUDA/HIP trellis encoder kernels via `nvcc`/`hipcc` + `ninja` (or Metal shaders on macOS) and caches them in `~/.cache/fitq/torch_ext` (takes ~30–60 seconds once, then instant on subsequent runs).

> **Optional fast kernels for hybrid linear-attention / DeltaNet / Mamba models:** Conversion works out of the box via PyTorch's reference fallback, but installing `pip install flash-linear-attention causal-conv1d` significantly speeds up linear-attention/SSM layers during `H_out` backward passes, sensitivity probing, and activation capture. (`fitq quantize` automatically checks for both and prints an advisory if either is missing.)

### Hardware Sizing Matrix

| Model Class | Minimum GPU VRAM | Host RAM | Fast Scratch Disk (`<out>.work`) | Multi-GPU Scaling |
|---|---:|---:|---:|---|
| **Dense `0.6B–14B`** | `12–16 GB` | `32 GB` | `10–30 GB` | Optional (`--gpus 0,1`) |
| **Dense `32B–70B`** | `24 GB` | `64 GB` | `50–120 GB` | Yes (`--gpus auto`) |
| **MoE `30B–120B`** | `24–48 GB` | `64–128 GB` | `100–250 GB` | Yes (lead + expert workers via `--gpus auto`) |
| **Large MoE `200B–600B+`** | `48–80 GB` | `128–256 GB` | `250–600 GB` | Yes (`--gpus 0,1,2,3,...`) |

- **Supported conversion GPUs:**
  - **NVIDIA CUDA:** Ampere (`sm_80`/`sm_86`: RTX 3090, A100, CMP 170HX), Ada (`sm_89`: RTX 4090), Hopper (`sm_90`: H100/H200), and Blackwell (`sm_120`/`sm_121`: RTX 5090, B200, GB10).
  - **AMD ROCm / HIP:** Wave32 GPUs (`RDNA3` / `RDNA4`) with ROCm PyTorch + `hipcc` (CDNA Wave64 GPUs are not supported and are refused explicitly).
  - **Apple Silicon (`MPS`):** Bit-exact Metal trellis encoder via `pip install -e ".[mps]"`.
- **Disk tip:** `<out>.work` holds temporary hidden states and per-layer checkpoints during conversion. Put `--work` on a fast local SSD; `fitq quantize` deletes `<out>.work` automatically once final verification passes (pass `--keep-work` if you want to inspect or reuse it, or `--low-disk` on tight storage to delete each `work/layers/*.pt` file immediately after copying it into `model.fitq` — disabling crash-resume during final assembly).
- **Giant MoE layers (`> 64 GB/layer`):** `--offload-experts auto` (the default) automatically keeps routed MoE expert weights in host RAM using shared memory-mapped reads on POSIX (`--expert-source auto|mmap|copy`, eliminating per-worker private RAM duplication) and streams bounded chunks (`<= 4 GiB` per chunk, customizable via `--offload-expert-chunk N`) to GPU whenever a single layer's experts exceed available GPU VRAM headroom, with zero overhead when a layer fits on GPU. Pass `--offload-experts always` to force CPU offload or `--offload-experts never` to disable it.

---

## 3. End-to-End Walkthroughs (Every Common Scenario)

Always start with **`fitq plan`** before spending GPU time. It runs on CPU in seconds, reads only `config.json` and safetensors headers, and confirms architecture support, final size, and VRAM fit.

---

### Scenario 1 — Quick First Conversion (Small/Medium Dense Model)
**When to use:** You want a fast result to test a model or verify your setup (`--quality fast` skips the backward `H_out` pass and uses one-sided input-Hessian LDLQ).

```bash
# 1. Preview the 4.0 bpw plan (CPU only — downloads config/headers only)
fitq plan --model Qwen/Qwen3-8B --bpw 4.0

# 2. Quantize (omitting --text uses the bundled offline 7-domain calibration corpus)
fitq quantize \
  --model Qwen/Qwen3-8B \
  --bpw 4.0 \
  --quality fast \
  --out ./Qwen3-8B-FITQ-4.0bpw

# 3. Verify integrity (already run at the end of quantize; can be re-run any time)
fitq verify ./Qwen3-8B-FITQ-4.0bpw

# 4. Measure quality on held-out text (omitting --text uses the bundled strictly disjoint 7-domain eval set)
fitq eval \
  --orig Qwen/Qwen3-8B \
  --quant ./Qwen3-8B-FITQ-4.0bpw \
  --rows 32 --seq-len 2048 \
  --out ./eval_fast.json
```

---

### Scenario 2 — Careful Production Conversion (Dense Model, Custom Calibration)
**When to use:** You want high accuracy for daily use or publishing. Default `--quality max` runs sensitivity-guided mixed-width allocation, two-sided block LDLQ with `H_out`, `2x` search effort, and `256` dense calibration rows; pass `--quality standard` explicitly if you want a quicker two-sided run (`128` rows, `1x` effort, no sensitivity scan).

```bash
# 1. Plan with exact size target (or --bpw)
fitq plan --model /models/Llama-3.3-70B-Instruct --bpw 4.0

# 2. Quantize with domain-weighted calibration data across available GPUs (uses --quality max by default; pass --quality standard for a quicker 1x/128-row run)
fitq quantize \
  --model /models/Llama-3.3-70B-Instruct \
  --text code=./calib/code.jsonl \
  --text chat=./calib/chat.jsonl \
  --text math=./calib/math.jsonl \
  --domain-weights code=0.4,chat=0.35,math=0.25 \
  --bpw 4.0 \
  --gpus auto \
  --out ./Llama-3.3-70B-FITQ-4.0bpw

# 3. Evaluate on strictly held-out data
fitq eval \
  --orig /models/Llama-3.3-70B-Instruct \
  --quant ./Llama-3.3-70B-FITQ-4.0bpw \
  --text ./heldout/eval_mix.jsonl \
  --rows 32 --seq-len 2048 \
  --out ./eval_max.json
```

---

### Scenario 3 — Fitting a Specific GPU VRAM & Context Window
**When to use:** You don't care about an abstract "bpw" number — you want the highest-quality checkpoint that fits on your exact GPU(s) at your desired context length and user concurrency.

```bash
# 1. Omit --context first to print a Context Tradeoff Menu (32K..256K) for your hardware
fitq plan --model Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --users 1 --kv-dtype q8

# 2. Lock a context length (e.g. 64K) and inspect the exact mixed-width breakdown
fitq plan --model Qwen/Qwen3-30B-A3B --vram 24G --cards 1 --context 64k --kv-dtype q8

# 3. Quantize directly to that VRAM + context target (uses --quality max by default; pass --quality standard or --quality fast for quicker runs)
fitq quantize \
  --model Qwen/Qwen3-30B-A3B \
  --text ./calib.jsonl \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --out ./Qwen3-30B-A3B-FITQ-24G-64K
```

- **Multi-card & multi-node serving (default out of the box):** Cut/row-parallel input Hadamard blocks (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap at `128` by default while replicated inputs stay wide (`2048`/`4096`), so every checkpoint supports multi-node tensor parallelism (`TP=1, 2, 3, 4, 8` and `384`-wide slices) with zero flags. Pass `--single-node` if you only deploy on `1–2` nodes and want uncapped wide blocks on cut inputs.
- **Mixed-GPU & Pipeline-Parallel planning (`--vram 32G,24G` / `--parallel pp`):** Pass comma-separated per-card capacities (e.g. `--vram 32G,24G` or `--vram 96G,64G,64G,64G,64G`) to automatically plan an exact Pipeline-Parallel (`--parallel pp`) stage split accounting for Stage 0 embeddings/vision, final-stage `lm_head`/drafter, and per-card KV/scratch/reserve headroom, outputting the exact `VLLM_PP_LAYER_PARTITION` split. You can also pass `--parallel pp` explicitly with symmetric cards (`--vram 24G --cards 2 --parallel pp`).
- **Optional drafter reservation:** Pass `--drafter t6` (or `--drafter 1.2GiB`) to reserve VRAM for a speculative drafter when computing your budget.
- **Prompt / prefix caches (`--reserve`):** `--vram` budgets the active KV cache (`--context` × `--users`), runtime scratch, and a default `2.0 GiB` safety reserve per card (assuming any secondary prompt/prefix cache lives in host RAM or spills there cleanly). If you want extra GPU VRAM kept open for an on-GPU prompt or prefix cache, raise `--reserve` (for example, `--reserve 6GiB`).

---

### Scenario 4 — Maximum Quality on a Mixture-of-Experts (MoE) or Hybrid Model
**When to use:** **`--quality max` is now the default** for `fitq plan` and `fitq quantize`, giving every MoE and hybrid (linear-attention/SSM + full-attention) model full sensitivity-guided mixed-width allocation, two-sided Hessians, and `2x` search effort automatically — especially valuable at `2.8–4.5 bpw`, where every bit lands where it reduces output distortion most. (Pass `--quality standard` or `--quality fast` if you want to opt down for quicker runs.)

`--quality max` automatically inserts a split **sensitivity scan** before conversion:
- It runs a **fast `32`-row FP32 KL probe** across your calibration domains to measure real per-layer and per-sublayer sensitivity (separating attention/linear-attention from MLP/MoE blocks so hybrid layers never distort each other's bit budgets).
- On MoE models, it pairs that `32`-row KL sweep with an **automatic adaptive clean routing pass (`--route-rows auto`)** that streams clean routing batches up to an architecture-scaled ceiling until low-hit tail fraction stabilizes (`<= 5%`) and expert rankings converge (`Spearman >= 0.99`), capturing reliable per-expert routing usage and routed energy without slowing down KL probes.
- Using those measured KL curves and routing counts, the allocator assigns **per-expert bit widths** (heavily-used or sensitive experts get `t4`/`t5`/`t6`; rarely-triggered or insensitive experts drop to `t3`/`t3p5`).
- `fitq quantize` also enables an **automatic coverage pool** (`--coverage auto`): because rare MoE experts barely see any tokens in a short calibration batch, FITQ automatically streams extra calibration rows through each layer until every expert has seen enough tokens for stable statistics.

```bash
# 1. Plan for 2x 64 GB GPUs (multi-node TP compatible out of the box)
fitq plan \
  --model /models/My-Large-MoE \
  --target-gb 114 \
  --cards 2 \
  --quality max

# 2. Quantize across all GPUs (lead card captures layers; worker cards quantize expert chunks in parallel)
fitq quantize \
  --model /models/My-Large-MoE \
  --text code=./calib/code.jsonl \
  --text chat=./calib/chat.jsonl \
  --text tools=./calib/tools.jsonl \
  --target-gb 114 \
  --cards 2 \
  --quality max \
  --gpus auto \
  --out ./My-Large-MoE-FITQ-114GB

# 3. Held-out evaluation (streams 1 layer at a time — fits on 1 GPU)
fitq eval \
  --orig /models/My-Large-MoE \
  --quant ./My-Large-MoE-FITQ-114GB \
  --text ./heldout/eval_mix.jsonl \
  --rows 32 --seq-len 2048 \
  --out ./eval_moe.json
```

- **Speed-tuned MoE option:** Add `--prefer-speed` on MoE models to cap always-read non-expert layers at `t6` with mild active-read weighting (faster decode with minimal quality trade-off).
- **Disable per-expert splits if an engine requires uniform expert widths per layer:** Pass `--no-per-expert`.

---

### Scenario 5 — Aggressive Low-Bit Compression (`< 3.0 bpw`)
**When to use:** Squeezing a 25–35B MoE onto a single `24 GB` card (e.g. `2.89 bpw`) or testing extreme compression (`t2` / `t2p5`).

Because `2.0` and `2.5`-bit quantization is noticeably more sensitive to calibration quality and takes longer per tile to search, FITQ refuses to place more than `1B` weights at `t2`/`t2p5` unless you explicitly opt in with **`--allow-lowbit`**:

```bash
fitq quantize \
  --model /models/My-26B-MoE \
  --text ./calib_multi_domain.jsonl \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --quality max \
  --allow-lowbit \
  --out ./My-26B-MoE-FITQ-24G
```

**Best practices below `3.5 bpw`:**
- Always use `--quality max` (sensitivity allocation matters far more at `2.5–3.5 bpw` than at `4.5+ bpw`).
- Always supply multi-domain calibration text (not just WikiText).
- Always run `fitq eval` on held-out text to verify high-confidence flips stay tiny.

---

### Scenario 6 — Vision-Language Models (VLMs)
**When to use:** Your checkpoint contains a vision encoder (`visual.*` / `vision_tower.*` / `multi_modal_projector.*`).

FITQ detects vision towers automatically and gives you three modes via `--vision`:
- `--vision int8` *(default)* — Stores 2D vision projection matrices as `int8row` (~2× smaller than BF16, virtually lossless) and keeps 1D norms/biases/convolutions exact.
- `--vision exact` — Keeps the entire vision tower unmodified in original BF16/FP16.
- `--vision omit` — Drops all vision-tower tensors for a smaller text-only checkpoint.

```bash
# Keep vision tower in compact int8row and include its size in the GPU VRAM budget
fitq quantize \
  --model /models/My-VLM \
  --text ./calib.jsonl \
  --vram 24G --cards 1 --context 64k \
  --vision int8 \
  --include-vision-vram \
  --out ./My-VLM-FITQ
```

---

### Scenario 7 — Converting a Speculative Drafter (`fitq drafter`)
**When to use:** You have a standalone speculative draft model (such as DFlash2) to pair with your quantized target model.

FITQ drafters pair **generically** by `(model_type, config_sha256)`, so one drafter file works across every bit-width (`2.89 bpw`, `3.90 bpw`, `4.70 bpw`, etc.) of the same base model:

```bash
fitq drafter \
  --model /models/My-Model-DFlash2 \
  --target ./My-Model-FITQ-4.0bpw \
  --linear t6 \
  --out ./My-Model-DFlash2-FITQ-6.00bpw

# Convert a built-in MoE/MLA drafter prefix (e.g. DeepSeek-V4.1 mtp.* DSpark) with TP4-safe rotations
fitq drafter \
  --model /models/DeepSeek-V4.1-Flash \
  --prefix mtp. \
  --target ./DeepSeek-V4.1-Flash-FITQ \
  --linear t4 \
  --tp-safe 4 \
  --out ./drafter.fitq

# Verify the drafter folder or standalone file too
fitq verify ./My-Model-DFlash2-FITQ-6.00bpw
```

- `--linear` supports `plain8` *(default, unrotated — best acceptance rate)*, `t6`, `t5`, or `t4`.
- Built-in MoE/MLA prefixes (`--prefix mtp.`) automatically quantize MLA attention linears (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), fuse per-expert routed MoE triplets (`w1`/`w3`/`w2` or `gate_proj`/`up_proj`/`down_proj`) into `gate_up` (with one shared per-layer input sign vector) and `down`, keep non-16-aligned scalar heads (such as `[1, D+r]` confidence projections) `exact`, and preserve routers/norms `exact`.
- Pass `--tp-safe N` (e.g. `--tp-safe 4`) to cap column-sharded input Hadamard blocks (`wo_b`, `w2`, `down`, `o_proj`, `down_proj`) so they divide `K // N` cleanly across `TP=N` ranks while keeping wide blocks on replicated inputs.
- Pass `--pin-target-weights` only if you want to lock the drafter to one specific target `.fitq` file's `weights_sha256`.

---

### Scenario 8 — Brand-New or Unfamiliar Models (The 4 Support Tiers)

What happens if a model launched yesterday and FITQ has never seen it before? **Run `fitq plan --model <MODEL>` first.** FITQ follows a strict, fail-loud 4-tier ladder:

| Tier | What kind of model? | What you do |
|---|---|---|
| **Tier 1: Built-in profiles & plugins** | Models with dedicated profiles in `fitq/format/models/*.json` and plugins in `fitq/convert/families/*.py` (`qwen3_5`, `qwen3_5_moe`, `qwen4_moe`, `qwen4_exp`, `glm5_next`, `inkling2_loop`, `olmoe`, `phi3`, `nanbeige43_33b`, plus **`ergo`** (`Amazon-FMR/Ergo` BF16/MXFP8/MXFP4) and **`deepseek_v41`** (`DeepSeek-V4.1-Flash` FP8/FP4) — verified on real HF headers + synthetic GPU checkpoints; full-scale runs pending) | **Nothing extra.** Auto-matched from `config.json`'s `model_type`. |
| **Tier 2: Standard HF dense & MoE** | Any standard `transformers` CausalLM (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `deepseek_v2`/`v3`, `cohere`, `internlm`, etc.) | **Nothing extra.** Auto-detected via `fitq/convert/settings.py`. If the Hub repo ships custom Python modeling files, add `--trust-remote-code`. |
| **Tier 3: Renamed tensors / custom prefixes** | A new model that uses standard `transformers` decoder layers, attention masks, and a known MoE router, but puts weights under an unusual prefix or tensor name | **Write a small JSON file** (copy the closest file in `fitq/format/models/*.json` and adjust `prefix`, `roles`, or `checkpoint_renames`) and pass `--model-settings ./my_model.json`. No Python edits required. |
| **Tier 4: Novel architecture primitives** | A brand-new architecture with a new MoE routing formula, a new linear-attention/SSM recurrence, cross-layer KV sharing, or looped layer visits not yet in `fitq` | **Drop-in 2-file plugin.** FITQ refuses loudly with an explicit error (for example, `router class FooTopKRouter is not known to the model settings`) rather than silently producing broken weights. Add `fitq/format/models/<family>.json` + `fitq/convert/families/<family>.py` decorated with `@register_family` / `@register_router` (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)). |

> **Important design rule — zero silent fallbacks:** FITQ never guesses an unknown router tie-break or silently drops unrecognized tensors. If `fitq plan` and `fitq quantize` accept a model, every tensor in the checkpoint is accounted for and every router is numerically verified against `transformers`' own forward pass before quantization starts.

---

## 4. What Happens Inside `fitq quantize` (Stages & Resuming)

When you run `fitq quantize`, it executes up to 6 resumable stages inside `<out>.work`:

1. **`ingest`** — Tokenizes your `--text` sources using the model's own tokenizer (and chat template for `messages` JSONL), packs fixed-length rows (`--calib-rows` × `--seq-len`), and saves `calib/tokens.pt` + `manifest.json`.
2. **`plan`** — Reads headers and builds the mixed-width map (`widthmap.json`).
3. **`sensitivity`** *(enabled by default via `--quality max` on mixed-width targets; skipped with `--quality standard` / `--quality fast`, precomputed `--sensitivity DIR`, or fixed `--bits`/`--width-map`)* — Runs a fast `32`-row layer-by-layer KL sensitivity probe over your calibration text paired with an automatic clean MoE routing pass (`--route-rows auto`) to measure per-layer, per-sublayer, and per-expert damage, then re-solves the mixed-width map using real measured sensitivity.
4. **`hout`** *(skipped with `--quality fast`)* — Runs chunked backward passes on the unquantized model to compute output-sensitivity matrices (`H_out` — measuring how strongly each layer's outputs affect final next-token probabilities). Automatically scales across `--gpus` if multiple cards are provided.
5. **`convert`** — Streams each decoder layer onto GPU one at a time, collects input-activation matrices (`H_in`) and MoE coverage activations, runs CUDA trellis search + error-feedback LDLQ rounding, quantizes `lm_head` and `embed_tokens`, copies exact tensors (norms, routers, biases), and assembles `<out>/model.fitq`.
6. **`verify`** — Runs full `fitq verify` on `<out>`. Only after **every** hash, scale, and format check passes does `fitq quantize` write `model.fitq.sha256` and delete `<out>.work`.

### Previewing before running (`--dry-run`)
Pass `--dry-run` to `fitq quantize` to validate all inputs and print the exact stage-by-stage execution plan JSON without touching a GPU.

### Resuming an interrupted run
Every layer and stage saves atomically into `<out>.work`. If a machine reboots or a job is stopped:
- **Re-run the exact same `fitq quantize` command.** Completed stages and layers are verified by cryptographic signature and skipped automatically.
- **Safety guard:** If you change a quantization option, bit budget, or calibration text while pointing at an existing `<out>.work`, FITQ refuses loudly instead of mixing incompatible partial layers. Use a fresh `--work` / `--out` path if you intentionally change settings.

---

## 5. Calibration Text — Formats & Best Practices

### Built-in Offline Defaults (Zero Flags Needed)
If you omit `--text`:
- **`fitq quantize`** uses the **bundled offline v4 7-domain calibration corpus** (`fitq/text/default_calib.jsonl.gz`, `6,947` permissive-license records across `7` domains and `21` sub-domains: `agentic` `20%` [SWE + single/parallel/multi-step/no-call native OpenAI tool schemas], `code` `16%`, `chat` `15%`, `multilingual` `14%`, `stem` `13%`, `long_context` `12%`, and `structured` `10%`, with `sub_lang`-stratified packing and zero-stitch MoE coverage out of the box).
- **`fitq eval`** uses the **bundled strictly disjoint v4 7-domain held-out eval set** (`fitq/text/default_eval.jsonl.gz`, `1,131` records across `7` domains and `21` sub-domains, audited for zero overlap with `default_calib.jsonl.gz`, `self_calib_seeds.jsonl.gz`, legacy `default_eval_v2`, and 7 public benchmarks: HumanEval, MBPP, LiveCodeBench, SWE-bench Verified, Multi-SWE-bench, BFCL, and GSM8K-test).

### Accepted `--text` Inputs (Repeatable)

| Format | Example | Notes |
|---|---|---|
| **Bundled default (omitted)** | *(omit `--text`)* | Offline v4 7-domain calibration (`fitq quantize`) or strictly disjoint v4 7-domain eval (`fitq eval`). |
| **JSONL (plain text / code)** | `--text ./docs.jsonl` or `./docs.jsonl.gz` | Auto-detects `"text"`, `"content"`, `"code"`, or `"prompt"` + `"completion"` from each JSON line (`.gz` supported transparently). |
| **JSONL (chat / tools / reasoning / ShareGPT)** | `--text ./chats.jsonl` | Auto-detects `"messages"` (taking precedence over preview `"text"` fields), `"conversations"` (ShareGPT `from`/`value`), `"instruction"` (+ `"input"`) + `"output"`, `"question"` + `"answer"`, `"problem"` + `"solution"`, or `"prompt"` + `"response"`/`"code"`. Preserves `tool_calls` (normalizing OpenAI stringified JSON arguments to dicts), `name`, `tool_call_id`, and reasoning fields (`reasoning_content`, `thinking`, `reasoning`, `<think>`, `<|begin_of_thought|>`), aligning `enable_thinking` with the tokenizer's `chat_template`. |
| **Plain `.txt` / `.txt.gz` or directory** | `--text ./my_corpus/` | Recursively reads `.jsonl`, `.jsonl.gz`, `.txt`, and `.txt.gz` files. Continuous `.txt` files are kept intact (never shattered on `\n\n` or shuffled) so long-document context stays coherent. |
| **Weighted categories** | `--text code=./code.jsonl --text chat=./chat.jsonl --domain-weights code=0.6,chat=0.4` | Controls exact row mix across domains (also used per-domain during `--quality max` sensitivity). |
| **Hugging Face dataset** | `--text hf:Salesforce/wikitext:wikitext-2-raw-v1` or `hf:org/ds:subset:split` | Streams from HF Hub using the same column auto-detection above (`split` defaults to `train`; use `hf:org/ds::split` when there is no subset, and `:test` or `:validation` for held-out eval). |
| **Pre-packed directory** | `--text ./packed_calib/` | Reuses an existing `tokens.pt` + `manifest.json` directly without re-tokenizing (warns if `manifest.json` records stitched rows). |

### Single-Document Calibration Packing (`--pack-mode single-doc` Default) & `--pack-mode pack`
By default (`--pack-mode single-doc`), FITQ places **one document per calibration row** (right-padded and masked via `valid_mask.pt` across sensitivity, `H_out`, and Hessian capture, with `0` cross-document seam contamination — especially helpful for recurrent/DeltaNet/SSM layers and own-model `self-calib` corpora, automatically scaling sensitivity rows when active token density is below `90%`). Pass **`--pack-mode pack`** to opt into faster two-pass document-diverse packing (which selects unbroken `seq_len` windows first, falls back to EOS-stitched rows with `conv1d` seam masking when needed, and accepts **`--no-stitch`** to refuse stitched rows outright).

### Public Multi-Domain Example (Custom Hugging Face Datasets)
If you want to customize beyond the bundled offline defaults, you can also stream standard public Hugging Face datasets directly — using `train` splits for calibration and separate `test` splits for held-out evaluation:

```bash
# 1. Quantize using public train splits across prose, chat, math, and code
fitq quantize \
  --model Qwen/Qwen3-30B-A3B \
  --text prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:train \
  --text chat=hf:HuggingFaceH4/ultrachat_200k::train_sft \
  --text math=hf:openai/gsm8k:main:train \
  --text code=hf:google-research-datasets/mbpp:sanitized:train \
  --vram 24G --cards 1 --context 64k --kv-dtype q8 \
  --quality max \
  --out ./Qwen3-30B-A3B-FITQ-24G

# 2. Evaluate on the matching held-out test splits (prints Overall + By Domain)
fitq eval \
  --orig Qwen/Qwen3-30B-A3B \
  --quant ./Qwen3-30B-A3B-FITQ-24G \
  --text prose=hf:Salesforce/wikitext:wikitext-2-raw-v1:test \
  --text chat=hf:HuggingFaceH4/ultrachat_200k::test_sft \
  --text math=hf:openai/gsm8k:main:test \
  --text code=hf:google-research-datasets/mbpp:sanitized:test \
  --rows 64 --seq-len 2048 \
  --out ./eval_public_multidomain.json
```

### How Much Calibration Text Do You Need?
- **Auto sizing (omit `--calib-rows`, default):** `256` rows for dense default `--quality max`; `128` rows × `2,048` tokens (`262,144` tokens) for dense `--quality standard`/`fast` and MoE base rows (pass `--calib-rows N` to override).
- **Automatic MoE coverage pool (`--coverage auto` + auto-sized coverage rows + automatic top-up):** On MoE models, `fitq quantize` automatically calculates extra coverage rows from the model's `(num_experts, top_k, hidden_size)` (override with `--coverage-rows N`) so even rarely-routed experts in `128–512`-expert models see enough tokens for clean Hessian statistics. If you pass a custom `--text` file (such as a `600`-prompt `fitq self-calib` output) that supplies your `128` base rows but runs short on extra MoE coverage rows, FITQ keeps **100% of base rows** (`H_out`, sensitivity, dense `H_in`) from your `--text`, consumes all remaining `--text` rows first, and automatically tops up only the missing extra coverage rows from bundled `default_calib.jsonl.gz` (deduplicated against `--text`, with a loud notice and `coverage_padded_rows` recorded in `manifest.json`). Pass **`--no-coverage-pad`** to refuse instead of padding from bundled `default_calib` (for example when using `fitq self-calib --preset large`).
- **On-policy self-calibration (`fitq self-calib`):** The bundled v4 7-domain default already matches strong multi-domain baselines out of the box. For specialized production workloads, aggressive low bitrates (`< 3.5 bpw`), or heavy reasoning (`<think>`) models, generate on-policy calibration replies with `fitq self-calib` using the bundled leak-disjoint **`2,091`-prompt seed bank** (`7` domains, `19` sub-domains, `10` multilingual languages, native OpenAI `tools` schemas), **`--preset standard` (`600`, default) / `--preset fast` (`300`) / `--preset large` (`1200`)** (legacy aliases `max`/`moe` also accepted, or explicit `--count N`, mutually exclusive with `--preset`), default **`--external-anchor 0.35`** (with per-domain sub-domain water-filling), default **`--thinking-mix 0,0,50,50`** (`low:50,off:50`, forcing thinking OFF on multilingual prompts and capping general-chat thinking `<= 15%`), **`--turns 1|2`** (`1` default), and **`--max-think-chars 4800`** with automatic same-domain spare-seed backfill.
  > **Important — UNQUANTIZED original model only:** Always point `fitq self-calib` at the **UNQUANTIZED original model (`BF16` / `FP16`)** served with its model-card sampling settings — **never** a quantized checkpoint.
- **Golden rule:** Never evaluate a model on the same text you calibrated it on. Keep a separate held-out file (or use the bundled disjoint default) for `fitq eval`.

---

## 6. Measuring Quality with `fitq eval`

`fitq verify` proves your `.fitq` file is mathematically intact and uncorrupted. **`fitq eval`** measures how close its actual next-token predictions stay to the original BF16 model, defaulting to **`--kl-mask auto`** (scoring assistant tokens only on chat rows and all tokens on raw prose/code; pass `--kl-mask off` for full-sequence comparison against older receipts).

```bash
# Zero-flag default: evaluates on the bundled strictly disjoint 7-domain held-out set (Overall + By Domain;
# pass --gpus auto on multi-GPU machines for bit-exact multi-GPU row sharding)
fitq eval \
  --orig Qwen/Qwen3-0.6B \
  --quant ./Qwen3-0.6B-FITQ-4.0bpw \
  --gpus auto \
  --out ./eval_report.json

# Custom multi-domain evaluation (auto-balances rows evenly across named domains and prints a By Domain table)
fitq eval \
  --orig /models/My-MoE \
  --quant ./My-MoE-FITQ-3.9bpw \
  --text code=./heldout/code.jsonl \
  --text math=./heldout/math.jsonl \
  --text chat=./heldout/chat.jsonl \
  --text tools=./heldout/tools.jsonl \
  --rows 64 --seq-len 2048 \
  --out ./eval_by_domain.json
```

### Example Output (Real Measured Run on `Qwen/Qwen3-0.6B` at `4.0 bpw`)

```text
FITQ Held-Out Evaluation Report
========================================================================
  Original model:     .../Qwen3-0.6B
  Quantized model:    .../qwen3_0p6b_fitq/model.fitq
  Evaluation text:    hf:Salesforce/wikitext:wikitext-2-raw-v1:test (8 rows x 512 tok = 4,088 predictions)
  Tensors applied:    198 across 28 layer pass(es) (20.2s)
------------------------------------------------------------------------
  Forward KL (mean):  0.042141 nats/tok  (p95=0.1384, p99=0.3654, max=2.0963)
  Top-1 agreement:    89.68%  (top-5: 99.61%)
  HC flips (p>=0.90): 0.0000%  (0 / 606)
  Perplexity:         38.866 vs. 38.031 orig  (+0.834 / +2.19%)
========================================================================
```

*(When 2 or more domains are provided, `fitq eval` prints a **By Domain** breakdown table; when `--seq-len > 2048`, it also prints a **By Position Bucket** table (`0-2K`, `2K-8K`, `8K-16K`, `16K-32K`, `32K-64K`, `64K+`) so you can spot late-context drift immediately.)*

### How Much Evaluation Text to Use

| Goal | Recommended Volume | Notes |
|---|---|---|
| **Default zero-flag bundled eval** | **`72` rows @ `4,096` + `12` rows @ `16,384` (`84` rows total)** | Runs automatically when `--text` is omitted: `12`/domain across the `6` pure-4K standard domains (`17` sub-domains) at `4K` plus `3`/sub-domain across the `4` `long_context` sub-domains (`long_agentic_swe`, `long_code_trees`, `long_papers`, `long_qa_synthesis`) at `16K` (so all `6` standard domains stay identical with or without `--no-long`). Pass `--no-long` to skip the `16K` pass (or let CUDA OOM fall back cleanly to `4K`), and `--gpus auto` to shard across multiple GPUs bit-exactly. |
| **Tight A/B comparison / publishing receipts (`--preset full`)** | **`340` rows @ `4,096` + `80` rows @ `16,384` (`420` rows total)** | Exact `20` docs in every single one of all `21` bundled sub-domains (`sub_lang`-stratified). High-confidence flips are rare on strong quants (`< 1` in `10,000` confident tokens), so `--preset full` gives tight per-sub-domain confidence intervals. |
| **Custom `--text` single-pass** | **`16–64+` rows × `4,096` tok** (explicit `--rows` / `--seq-len`) | Named domains (`code=`, `math=`, etc.) are balanced evenly by default (override with `--domain-weights`). `fitq eval` flags any domain with `< 8,192` tokens. |

### Unpacked Single-Doc Scoring, Token Masking, and Teacher BF16 Noise Floor
- **Unpacked single-document rows (no cross-document stitching):** `fitq eval` never stitches unrelated documents into one sequence. Each row holds a single document or conversation, right-padded and attention-masked cleanly so recurrent/DeltaNet/SSM and attention states never bleed across unrelated prompts.
- **Assistant-only token masking (`--kl-mask {auto,off}` & `--score-tokens {auto,assistant,all}`, both default `auto`):** On chat, tool-use, and reasoning rows (`messages` / `conversations` / Q&A), `auto` masks user/system prompts and scores **assistant reply tokens only** (including thinking traces, with `enable_thinking` aligned to whether the record contains reasoning); on plain prose/code rows, it scores all valid tokens. Pass `--kl-mask off` (or `--score-tokens all`) to score every token for apples-to-apples comparison against older receipts.
- **8-bit rotated activations by default (`--activation a8`):** `fitq eval` defaults to FITQ's reference **`a8`** route (`FORMAT.md` §9.2) — applying each tensor's stored input Hadamard rotation and per-token symmetric `INT8` activation quantization across dense layers, MoE experts, and `lm_head`. Pass `--activation a16` to evaluate weights alone with 16-bit activations and isolate activation vs. weight error.
- **Opt-out Teacher BF16 noise floor (on by default; `--no-teacher-noise` to skip):** While each original BF16 layer is already loaded in GPU memory (zero extra disk reads), `fitq eval` compares the **unquantized BF16 model against itself** at `bs=1` vs. the evaluation batch size on a domain-stratified subset (`--teacher-noise-rows 12` on the `4K` pass plus `4` long rows when the `16K` pass runs with `bs >= 2`, configurable). This measures each architecture's intrinsic BF16 batch-ordering drift floor and prints both the raw KL and the **`quant / floor` ratio** overall and per domain. Dense transformers typically have a tiny BF16 floor (`~0.001–0.002` KL), whereas deep recurrent / Gated-DeltaNet + multi-stream hyper-connection models can exhibit `4×–10×` higher unquantized BF16 floor (`~0.006–0.023` KL) — so comparing against the BF16 floor prevents misreading architectural BF16 chaos as quantization error.
- **Use genuinely long documents for `--seq-len > 2048`:** Supply full source repositories, books, or long transcripts when testing at `8K–64K`.
- **GPU-accelerated decode & VRAM-aware batch scaling:** `fitq eval` unpacks trellis weights and MoE expert batches directly on GPU, prefetches the next layer in the background, caches repeated physical layers on looped architectures within a host-RAM budget, keeps hidden states on GPU when VRAM allows, and automatically scales `--batch-size` by free VRAM (up to `32K` tokens/step on `>= 48 GiB`, `16K` on `>= 24 GiB`, `8K` below, with automatic OOM halve-and-retry) while printing position-bucketed KL (`0-2K`, `2K-8K`, `8K-16K`, etc.). For tight A/B comparisons across different GPU sizes, pass an explicit `--batch-size` (e.g. `--batch-size 4`) so BF16 GEMM tiling matches exactly.
- **Practical ceiling (`2K–64K` vs. `128K–1M`):** Because `fitq eval` runs stateless PyTorch layers without a KV cache so it works without an inference engine, standard attention models typically reach `32K–64K` on a single GPU (models with explicit `S × S` masks or eager attention cap lower). For **true `128K–1M` long-context evaluation** (needle-in-a-haystack, long-document recall) and **live serving checks** (quantized KV caches, engine kernel correctness, multi-turn generation, or coding benchmarks), run evaluations through your serving engine (such as TensorFold).

### How to Read the Metrics (Plain English)
- **Forward KL divergence (mean, nats/token) & `quant / BF16 floor` ratio:** The gold-standard measure of probability-distribution drift from the original model (`0.0000` = identical). Lower is better. Always read raw KL **alongside the Teacher BF16 noise floor** reported by `fitq eval`:
  - **Strong high-bit quant (`4.5–5.0+ bpw`):** typically **`~1.2×–2.5×`** of the model's own BF16 floor (raw KL `~0.004–0.015` on standard attention models, or `~0.025–0.045` on deep recurrent / DeltaNet + hyper-connection architectures whose BF16 floor is itself `~0.015–0.023`).
  - **Balanced mid-bit quant (`3.5–4.0 bpw`):** typically **`~2.5×–5×`** of the BF16 floor (very strong daily-driver quality).
  - **Small models (`0.6B–3B`) or aggressive `< 3.0 bpw` budgets:** naturally carry higher KL because each weight holds more capacity.
- **Row KL spread (`median` / `worst_row`):** Shows whether error is uniform across documents or concentrated in one outlier row or domain.
- **Top-1 / Top-5 agreement:** How often the quantized model's #1 next-token choice matches the original model's #1 choice (and how often the original's #1 stays in the quantized top-5).
- **High-confidence flips (`p ≥ 0.90`):** The most practical "sanity check" metric. When the original model is `≥ 90%` confident about the next token (syntax, variable names, facts, JSON punctuation), how often does the quantized model disagree? Strong quants stay very low relative to the model's BF16 floor (often `< 0.05%–0.15%`, and `0.00%–0.03%` on code/math/structured domains).
- **Perplexity (`orig` vs. `quant`):** Lower is better; check relative delta (`+0.2%` to `+2%` is typical for strong quants; a sudden `+10%+` jump signals a broken calibration or overly aggressive bit budget).
- **In-sample overlap warning:** FITQ automatically records compact hashes of whitespace-normalized calibration documents in `manifest.json` and `fitq_stats.json` (zero binary format change). If any evaluated document overlaps the calibration corpus — or if the exact same packed calibration file SHA-256 is passed to `fitq eval` — FITQ sets `in_sample_warning: true`, reports the overlap count and domains, and prints a loud warning.

---

## 7. Quick Reference & Troubleshooting

### Most-Used `fitq quantize` Flags

| Flag | Default | Meaning |
|---|---|---|
| `--model` | *(required)* | Local HF model dir or Hub repo ID |
| `--out` | *(required)* | Output FITQ model folder |
| `--bpw` / `--target-gb` / `--vram` / `--bits` | *(pick one)* | Size or hardware target (`--vram` requires `--context`; supports comma-separated per-card capacities such as `--vram 32G,24G`) |
| `--parallel` | auto (`tp` scalar, `pp` comma-list) | Multi-card serving layout for `--vram` planning: `tp` (tensor parallel) \| `pp` (pipeline parallel, prints `VLLM_PP_LAYER_PARTITION`) |
| `--text` | Bundled 7-domain corpus (offline) | Calibration source (repeatable; `.jsonl`/`.jsonl.gz`, `.txt`/`.txt.gz`, dir, `cat=path`, `hf:...`) |
| `--quality` | `max` | `max` *(default)* (two-sided `H_in` + `H_out`, asymmetric `2x` effort, fast 32-row KL sensitivity & auto-scaled MoE routing pass; resolves cleanly to fixed-width two-sided + `2x` effort with `--bits`/`--width-map`) \| `standard` (two-sided `H_in` + `H_out`, `1x` effort, no sensitivity scan) \| `fast` (one-sided `H_in` only, `1x` effort) |
| `--effort` | `2x` (`max`), `1x` (`standard`/`fast`) | Trellis search effort override: `1x`, `2x` (asymmetric per-code max effort: `t2=2048`, `t2p5=1024`, `t3=512` constrained, `t3p5`–`t6=1024` dense / `512` routed), or `keep<N>` |
| `--gpus` | single `cuda` | `auto` (all visible GPUs) or comma-separated IDs (e.g. `0,1,2,3`) |
| `--cards` | `1` | Serving GPU count (for VRAM planning; checkpoints are multi-node TP safe by default) |
| `--single-node` | off | Opt-in uncapped wide input Hadamard blocks on row-parallel inputs for 1–2 node deployments |
| `--context` / `--users` / `--kv-dtype` | `None` / `1` / `bf16` | Serving context window, concurrency, and KV cache dtype (`bf16` or `q8`) |
| `--reserve` | `2.0GiB` | Per-card VRAM safety reserve (raise to leave extra room for on-GPU prompt/prefix caches) |
| `--vision` | `int8` | VLM vision tower mode: `int8` \| `exact` \| `omit` |
| `--embedding` | `int8row` | Token embedding storage: `int8row` *(default, per-row int8)* \| `exact` *(uncompressed as shipped)* |
| `--table` | `int8row` | Host-side lookup table width (e.g. PLE/Engram tables): `int8row` *(default)* \| `t4` \| `t6` \| `exact` |
| `--role-widths` | *(none)* | Constrain allowed FITQ codes per tensor role (e.g. `lm_head=plain8,experts_down=t3..t4`; also on `fitq plan`) |
| `--mtp` | `keep` | Built-in Multi-Token Prediction (MTP) drafting block: `keep` (default, packed4) \| `omit` |
| `--pack-mode` | `single-doc` | Calibration row packing: `single-doc` *(default, zero cross-doc seams)* \| `pack` *(faster stitched packing)* |
| `--calib-rows` / `--seq-len` | auto (omit) / `2048` | Calibration shape (`--seq-len auto` & `--sensitivity-max-tokens auto` available to auto-expand for sparse-attention models; omitting `--calib-rows` auto-selects `256` dense `max` [default], `128` dense `standard`/`fast` & MoE base) |
| `--preserve-thinking` | auto | Control reasoning/thinking rendering during text ingest |
| `--coverage-rows` | auto (omit) | Explicit extra MoE coverage pool rows (omitting auto-scales from expert count, `top_k`, and hidden size) |
| `--no-coverage-pad` | off (auto-pad ON) | MoE only: refuse instead of topping up missing extra coverage rows from bundled `default_calib` when custom `--text` is short |
| `--no-stitch` | off | With `--pack-mode pack`: refuse stitched multi-doc rows (require 100% unbroken single-document windows) |
| `--allow-lowbit` | off | Required to place `> 1B` weights at `2.0` or `2.5` bits (also available on `fitq plan`, where default is off to match `fitq quantize`) |
| `--trust-remote-code` | off | Allow custom Hub modeling/tokenizer code |
| `--model-settings` | auto | Explicit custom model settings JSON path |
| `--work` / `--keep-work` | `<out>.work` / off | Scratch directory location and retention toggle |
| `--allow-converter-upgrade` | off | Resume an existing `--work` directory after a converter code update when only `package.sha256` differs (original signature stays in `state.json`, so subsequent resumes on the upgraded tree also require this flag; any version/config/recipe/model/text mismatch is still refused) |
| `--low-disk` | off | Delete each `work/layers/*.pt` immediately after copying into `model.fitq` (disables crash-resume during final assembly; incompatible with `--keep-work`) |
| `--offload-experts` | `auto` | Within-layer MoE expert CPU offload: `auto` (triggers only when a layer's routed experts exceed GPU VRAM headroom) \| `always` \| `never` |
| `--expert-source` | `auto` | Offloaded expert host storage on POSIX: `auto` *(uses shared `mmap` when offloading)* \| `mmap` \| `copy` |
| `--offload-expert-chunk` | auto (`<= 4 GiB`) | Routed experts per GPU transfer chunk when `--offload-experts` is active |
| `--dry-run` | off | Validate inputs and print stage plan JSON without running |

### Most-Used `fitq eval` Flags

| Flag | Default | Meaning |
|---|---|---|
| `--orig` / `--quant` | *(required)* | Original BF16 HF model and quantized FITQ model folder |
| `--text` | Bundled v4 7-domain eval set | Held-out eval text (repeatable; unpacked single-doc rows) |
| `--preset` | *(none)* | Evaluation preset (mutually exclusive with `--rows`): `full` (`340` rows @ `4K` + `80` rows @ `16K` = `420` rows, `20`/sub-domain across all `21` sub-domains; default without `--preset` is `72` @ `4K` + `12` @ `16K` = `84` rows) |
| `--rows` / `--seq-len` | dual-pass `72@4K + 12@16K` (bundled) / `72@4096` (custom) | Explicit `--rows` or `--seq-len` runs a single pass with the specified row count / max token length |
| `--no-long` | off | Skip the `16K` `long_context` pass (runs only the `6` pure-4K standard domains / `17` sub-domains at `4K`: `72` rows default, `340` rows with `--preset full`) |
| `--gpus` | single device | Shard rows bit-exactly across multiple GPUs: `auto` (all visible GPUs) or comma-separated IDs (e.g. `0,1,2,3`); single-GPU specs run in-process with zero subprocess overhead |
| `--kl-mask` | `auto` | `auto` (assistant-only KL on chat rows, all tokens on raw prose/code) \| `off` (score all tokens) |
| `--score-tokens` | `auto` | `auto` (assistant tokens on chats, all tokens on raw text) \| `assistant` \| `all` |
| `--activation` | `a8` | `a8` (FITQ rotated INT8 activations, default) \| `a16` (weights only, 16-bit activations) |
| `--sim-tp` | `1` | Simulate serving-faithful `TP=N` per-rank `a8` activation quantization across row-parallel projections (`1` = standard single-rank) |
| `--no-teacher-noise` | off (floor ON) | Skip the unquantized BF16 `bs=1` vs. batch noise-floor reference pass |
| `--teacher-noise-rows` | `12` | Domain-stratified row count used for the Teacher BF16 noise-floor check (`+4` long rows when the `16K` pass runs with `bs >= 2`) |
| `--batch-size` | auto | Explicit batch size for exact cross-GPU A/B reproducibility |
| `--domain-weights` | equal | Domain sampling weights (e.g. `chat=1,code=1,math=1,...`) |
| `--dump-flips` | *(optional)* | Write per-flip JSONL diagnostics (`doc_id`, `domain`, `sub_domain`, `pos`, margins, KL, top-1 IDs) for every high-confidence flip |
| `--out` | *(optional)* | Save full machine-readable `fitq-eval/1` JSON report to a file |
| `--json` | off | Print the JSON report to stdout instead of the formatted table |

### Common Issues & Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `refused: >1B weights at 2/2.5 bits` | Safety guard for aggressive low-bit plans | Add `--allow-lowbit` (and prefer `--quality max` + custom `--text`). |
| `router class ... is not known` | Brand-new MoE router not yet in `ROUTER_FUNCTIONS` | See [Scenario 8 (Tier 4)](#scenario-8--brand-new-or-unfamiliar-models-the-4-support-tiers) and [`CONTRIBUTING.md`](../CONTRIBUTING.md); register a pinned router function via `@register_router` in a family plugin under `fitq/convert/families/`. |
| `ninja is required to load C++ extensions` | `ninja` binary not on `PATH` | Reinstall with `pip install -e ".[cuda]"` (FITQ auto-discovers `ninja.BIN_DIR` when installed). |
| Resume refused (`signature mismatch`) | Changed flags, bit budget, or `--text` with an existing `<out>.work` | Re-run with the exact original arguments to resume, or point `--out` / `--work` to a new directory. |
| Out of host RAM during `hout` (output-sensitivity pass) | Too many calibration rows buffered on CPU | Reduce `--calib-rows` (e.g. `64`) or `--seq-len` (e.g. `1024`), or use `--quality fast`. |
| High KL or high-confidence flips on `fitq eval` | Too few bits for model size, or mismatched calibration text | Increase `--bpw` by `0.3–0.5`, ensure `--quality max` (default) is active, and supply domain-matched `--text`. |

---

## 8. Plain-English Glossary

| Term | Plain-English Meaning |
|---|---|
| **`H_in` (input Hessian)** | Measures which *input* channels to a linear layer are most active on your calibration text (`E[x x^T]`). Always computed during conversion. |
| **`H_out` (output sensitivity / `hout`)** | Measures which *output* channels of a layer matter most to the model's final next-token predictions, computed via a backward pass. Enabled in `--quality standard` and `max`; skipped in `--quality fast`. |
| **One-sided vs. Two-sided rounding** | **One-sided** compensates quantization error using input activations (`H_in`) only (`--quality fast`). **Two-sided** weights errors on *both* inputs (`H_in`) and outputs (`H_out`), improving accuracy at low bit-widths (`--quality standard` / `max`). |
| **LDLQ** | Block error-feedback rounding (the same family as GPTQ): after quantizing each 16-column block of weights, remaining columns are adjusted to cancel out the rounding error along high-importance directions. |
| **Hadamard rotation** | An exact orthogonal sign-flip + Walsh–Hadamard transform applied before quantization to spread outlier weights evenly across rows and columns. |
| **Trellis codes (`t2`–`t6`)** | FITQ's seven packed matrix formats (`2.0`, `2.5`, `3.0`, `3.5`, `4.0`, `5.0`, `6.0` bits/weight) that decode 4 `INT8` weights per step with pure 32-bit integer arithmetic and zero lookup tables. |
| **`plain8` / `int8row` / `exact`** | Higher-precision storage kinds used for sensitive tensors: `plain8` (rotated 8-bit matrices like `lm_head`), `int8row` (8-bit per-row tables like token embeddings and vision projections), and `exact` (unmodified norms, routers, and tiny gates). |
| **Coverage pool (`--coverage auto`)** | Extra calibration rows streamed automatically on MoE models so rarely-routed experts see enough tokens to get reliable statistics. |
| **Universal multi-node TP (default) / `--single-node`** | By default, row-parallel inputs (`o_proj`, `out_proj`, `down_proj`, expert `down`) cap Hadamard blocks at `128` so checkpoints split cleanly across multi-node tensor parallelism out of the box; pass `--single-node` to opt into uncapped wide blocks on cut inputs. |
| **MTP (Multi-Token Prediction)** | A built-in speculative drafting block shipped inside some base checkpoints (`--mtp keep` quantizes and includes it by default; `--mtp omit` optionally drops it when using a standalone drafter). |
| **PLE / Engram tables** | Large n-gram embedding lookup tables used by certain architectures (such as Qwen3.8-Flash-Next and DeepSeek-V4.1) that live in host RAM rather than GPU VRAM. |
| **High-confidence token flips** | In `fitq eval`, how often the quantized model picks a different top token when the original BF16 model was `≥ 90%` confident. |
