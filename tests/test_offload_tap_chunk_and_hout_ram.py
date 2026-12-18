"""Regression tests for non-driver tap_chunk=0 expert offload planning,
MoE routed-expert exclusion in estimate_hout_segment_terms, and
--max-host-ram concurrency capping in _build_hout_waves_plan.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import torch

from fitq.budget.memory import estimate_hout_segment_terms, hout_offload_vram_headroom_bytes
from fitq.convert.families.base import FamilyAdapter
from fitq.convert.families.deepseek_v41 import _SPARSE_ATTN_Q_CHUNK, _sparse_attn_pytorch
from fitq.quantize import _build_hout_waves_plan


REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeTensorMeta:
    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape


class _FakeArch(FamilyAdapter):
    """Minimal FamilyAdapter stub for exercising _plan_layer_offload without GPU weights."""

    def __init__(self, free_vram_bytes: int, *, tap_chunk: int | None):
        self.moe = True
        self.dtype = torch.bfloat16
        self.st = SimpleNamespace(arch={"experts": {"module": "ffn.experts"}})
        self._offload_free_vram_override = free_vram_bytes
        self.offload_log = lambda _msg: None
        self.configure_expert_offload(mode="auto", tap_chunk=tap_chunk)

    def _free_vram_bytes(self) -> int:
        return int(self._offload_free_vram_override)

    def new_layer(self, l: int):
        raise NotImplementedError


def _dsv41_layer_raw() -> dict[str, _FakeTensorMeta]:
    """DeepSeek-V4.1-Flash layer shapes: 384 experts (25.31 GiB BF16) + 0.31 GiB dense."""
    return {
        "ffn.experts.gate_up_proj": _FakeTensorMeta((384, 4608, 5120)),
        "ffn.experts.down_proj": _FakeTensorMeta((384, 5120, 2304)),
        "attn.wq_b.weight": _FakeTensorMeta((32768, 1280)),
        "attn.wo_a.weight": _FakeTensorMeta((8192, 5120)),
    }


def test_non_driver_load_arch_callers_pass_tap_chunk_zero():
    """Every non-driver stage (hout, hout_run, eval, eval_shards, auto_sensitivity)
    never allocates ExpertTap and must pass tap_chunk=0 to load_arch()."""
    rel_paths = [
        "fitq/convert/hout.py",
        "fitq/convert/hout_run.py",
        "fitq/eval.py",
        "fitq/eval_shards.py",
        "fitq/budget/auto_sensitivity.py",
    ]
    for rel in rel_paths:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "load_arch"
        ]
        assert calls, f"{rel}: expected at least one load_arch() call"
        for call in calls:
            kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
            assert "tap_chunk" in kw, f"{rel}:{call.lineno}: load_arch() missing tap_chunk=0"
            assert isinstance(kw["tap_chunk"], ast.Constant) and kw["tap_chunk"].value == 0, (
                f"{rel}:{call.lineno}: expected tap_chunk=0"
            )


def test_plan_layer_offload_tap_chunk_zero_keeps_experts_on_64g_gpu_with_planted_fault():
    """On a 64 GiB card (61.86 GiB free), a 25.31 GiB MoE layer must stay on GPU when
    tap_chunk=0; planted fault (tap_chunk=None -> default 64) falsely triggers CPU offload."""
    free_vram = int(61.86 * (1 << 30))
    raw = _dsv41_layer_raw()

    arch_fixed = _FakeArch(free_vram, tap_chunk=0)
    offloaded, chunk = arch_fixed._plan_layer_offload(raw, "layer 0")
    assert offloaded == set()
    assert chunk is None

    # Planted-fault control: omitting tap_chunk falls back to 64 (+26.64 GiB phantom VRAM)
    # and falsely offloads all 384 experts to CPU RAM.
    arch_buggy = _FakeArch(free_vram, tap_chunk=None)
    offloaded_bug, chunk_bug = arch_buggy._plan_layer_offload(raw, "layer 0")
    assert len(offloaded_bug) == 2
    assert chunk_bug is not None and chunk_bug > 0


def test_estimate_hout_segment_terms_excludes_role_experts_kind_packed():
    """classify() returns (role, storage_kind) where routed experts use role='experts',
    kind='packed' (e.g. deepseek_v41.json). Those must be excluded from dense hout_acc_bytes."""

    class _StubCk:
        def __init__(self, shapes):
            self._shapes = shapes

        def info(self, k):
            return {"shape": self._shapes[k], "data_offsets": (0, 0)}

    class _StubSettings:
        def host_side(self, _k):
            return False

        def classify(self, k):
            if ".experts." in k:
                return ("experts", "packed")
            return ("attn", "packed")

    shapes = {
        "layers.0.attn.wq_b.weight": (4096, 1280),
        "layers.0.ffn.experts.0.w1.weight": (2304, 5120),
        "layers.0.ffn.experts.0.w2.weight": (5120, 2304),
        "layers.0.ffn.experts.1.w1.weight": (2304, 5120),
        "layers.0.ffn.experts.1.w2.weight": (5120, 2304),
    }
    arch = SimpleNamespace(
        dtype=torch.bfloat16,
        st=_StubSettings(),
        no_grad_linears=(),
        moe=True,
        n_layers=1,
        D=5120,
        tc=None,
        ck=_StubCk(shapes),
        layer_prefix=lambda l: f"layers.{l}.",
        layer_names=lambda _l: list(shapes.keys()),
    )
    _lb, acc_b, max_g = estimate_hout_segment_terms(arch, experts="off")
    # Only layers.0.attn.wq_b (out_dim=4096) should be counted: 4096^2 * 4 bytes.
    assert acc_b == 4096 * 4096 * 4
    assert max_g == 4096

    # Planted-fault control: if a dense linear is added with out_dim=8192, it IS counted.
    shapes["layers.0.attn.wo_a.weight"] = (8192, 5120)
    _lb2, acc_b2, max_g2 = estimate_hout_segment_terms(arch, experts="off")
    assert acc_b2 == (4096 * 4096 + 8192 * 8192) * 4
    assert max_g2 == 8192


def test_build_hout_waves_plan_honors_max_host_ram_when_offloading(tmp_path: Path, monkeypatch):
    """_build_hout_waves_plan keeps all 4 GPUs when experts fit on GPU, and caps parallel
    workers under --max-host-ram when CPU offload is active (always or layer > usable VRAM)."""
    common = dict(
        work_dir=tmp_path / "work",
        hout_dir=tmp_path / "work" / "hout",
        model_dir=tmp_path / "model",
        effective_text_dir=tmp_path / "calib",
        gpus=["0", "1", "2", "3"],
        stage_device="cuda",
        threads=4,
        hout_row_chunk="auto",
        hout_rows=108,
        n_est_rows=108,
        n_apps=40,
        seq_len=2048,
        hidden_size=5120,
        hc_mult=4,
        is_looped=False,
        model_settings=None,
        max_host_ram_bytes=96 << 30,
        is_moe=True,
    )
    # 25.3 GiB BF16 layer on 61.86 GiB free VRAM with small Gram dim (e.g. 4096): fits on GPU -> 4 GPUs.
    plan_gpu = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="auto",
        max_gram_dim=4096,
        free_vram_bytes_override=int(61.86 * (1 << 30)),
    )
    assert plan_gpu is not None
    assert len(plan_gpu["waves"][0]) == 4
    assert plan_gpu["wave_plan_params"]["max_host_ram_bytes"] == 96 << 30
    assert plan_gpu["wave_plan_params"]["max_gram_dim"] == 4096

    # DeepSeek-V4.1 (25.3 GiB layer, max_gram_dim=32768) on 61.86 GiB free VRAM (64 GiB card):
    # hout backward headroom (10 + 4.4 + 8 = 22.4 GiB) leaves ~39.5 GiB usable -> stays on all 4 GPUs.
    plan_dsv41_64g = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="auto",
        max_gram_dim=32768,
        free_vram_bytes_override=int(61.86 * (1 << 30)),
    )
    assert plan_dsv41_64g is not None
    assert len(plan_dsv41_64g["waves"][0]) == 4

    # Same DeepSeek-V4.1 on a tighter 48 GiB GPU (46 GiB free):
    # usable VRAM (~23.6 GiB) < 25.3 GiB layer weights -> triggers CPU offload and caps to 2 GPUs under 96 GiB.
    plan_dsv41_48g = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="auto",
        max_gram_dim=32768,
        free_vram_bytes_override=int(46.0 * (1 << 30)),
    )
    assert plan_dsv41_48g is not None
    assert len(plan_dsv41_48g["waves"][0]) == 2

    # Unknown or partial free VRAM (e.g. ROCm or incomplete nvidia-smi): auto MoE charges offload RAM -> capped to 2.
    import fitq.convert.runtime.subprocess_orch as so
    for smi_map in ({}, {"0": (int(61.86 * (1 << 30)), int(64 * (1 << 30)))}):
        monkeypatch.setattr(so, "query_nvidia_smi_gpus", lambda m=smi_map: m)
        plan_unknown_vram = _build_hout_waves_plan(
            **common,
            max_layer_params=int(13.6e9),
            offload_mode="auto",
            max_gram_dim=32768,
            free_vram_bytes_override=None,
        )
        assert plan_unknown_vram is not None
        assert len(plan_unknown_vram["waves"][0]) == 2

    # Direct check of hout_offload_vram_headroom_bytes on _FakeArch (64 GiB stays on GPU; 48 GiB offloads).
    hdr_dsv41 = hout_offload_vram_headroom_bytes(hout_acc_bytes=int(6.94 * (1 << 30)), max_gram_dim=32768)
    raw = _dsv41_layer_raw()
    arch_64g = _FakeArch(int(61.86 * (1 << 30)), tap_chunk=0)
    arch_64g.offload_vram_headroom_bytes = hdr_dsv41
    off_64, chk_64 = arch_64g._plan_layer_offload(raw, "layer 39")
    assert off_64 == set() and chk_64 is None
    arch_48g = _FakeArch(int(46.0 * (1 << 30)), tap_chunk=0)
    arch_48g.offload_vram_headroom_bytes = hdr_dsv41
    off_48, chk_48 = arch_48g._plan_layer_offload(raw, "layer 39")
    assert len(off_48) == 2 and chk_48 is not None and chk_48 > 0

    # Forced CPU offload (--offload-experts always) with 96 GiB cap: 31.3 GiB/shard -> capped to 2.
    plan_forced = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="always",
        max_gram_dim=4096,
        free_vram_bytes_override=int(61.86 * (1 << 30)),
    )
    assert plan_forced is not None
    assert len(plan_forced["waves"][0]) == 2

    # Auto offload on a monster layer (55 GiB BF16 > 51.86 GiB usable VRAM): capped to 1 shard.
    plan_huge = _build_hout_waves_plan(
        **common,
        max_layer_params=int(29.5e9),
        offload_mode="auto",
        max_gram_dim=4096,
        free_vram_bytes_override=int(61.86 * (1 << 30)),
    )
    assert plan_huge is not None
    assert len(plan_huge["waves"][0]) == 1


def _sparse_attn_reference(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float,
) -> torch.Tensor:
    """Original unchunked gather implementation used as 0-bit parity reference."""
    bsz, seqlen, n_heads, head_dim = q.shape
    k_sel = topk_idxs.shape[-1]
    if seqlen == 0 or k_sel == 0:
        return torch.zeros_like(q)
    valid = topk_idxs >= 0
    flat_idx = topk_idxs.clamp_min(0).long().reshape(bsz, seqlen * k_sel)
    kv_sel = kv.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, head_dim)).view(bsz, seqlen, k_sel, head_dim)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), kv_sel.float()) * float(softmax_scale)
    valid_m = valid.unsqueeze(2)
    scores = scores.masked_fill(~valid_m, float("-inf"))
    row_max = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
    exp_s = torch.where(valid_m, torch.exp(scores - row_max), torch.zeros_like(scores))
    sink_exp = torch.exp(attn_sink.float().view(1, 1, n_heads, 1) - row_max)
    probs = (exp_s / (exp_s.sum(dim=-1, keepdim=True) + sink_exp)).to(q.dtype)
    return torch.einsum("bshk,bskd->bshd", probs, kv_sel)


def test_sparse_attn_pytorch_chunked_checkpoint_parity_and_planted_fault():
    """Chunked + checkpointed _sparse_attn_pytorch matches unchunked reference bit-for-bit
    in forward (no-grad and grad-enabled) and matches backward gradients for both bsz=1
    (index_select path) and bsz=2 (gather path) across multiple chunks."""
    seqlen = _SPARSE_ATTN_Q_CHUNK + 44
    kv_len = seqlen + 64
    n_heads, head_dim, k_sel = 4, 32, 24
    scale = head_dim ** -0.5

    for bsz in (1, 2):
        for dtype in (torch.float32, torch.bfloat16):
            g = torch.Generator().manual_seed(1234 + bsz)
            q0 = torch.randn(bsz, seqlen, n_heads, head_dim, generator=g, dtype=torch.float32).to(dtype)
            kv0 = torch.randn(bsz, kv_len, head_dim, generator=g, dtype=torch.float32).to(dtype)
            sink0 = torch.randn(n_heads, generator=g, dtype=torch.float32) * 0.25
            topk = torch.randint(-4, kv_len, (bsz, seqlen, k_sel), generator=g, dtype=torch.int32)
            # Match causal token 0 from _get_window_topk_idxs: one valid key + all other slots masked (-1).
            topk[:, 0, :] = -1
            topk[:, 0, 0] = 0
            # Ensure every query row has at least one valid entry (as guaranteed by causal sliding window).
            topk[:, :, 0] = topk[:, :, 0].clamp_min(0)
            grad_out = torch.randn(bsz, seqlen, n_heads, head_dim, generator=g, dtype=torch.float32).to(dtype)

            # No-grad forward: exact 0-bit parity.
            with torch.no_grad():
                ref_ng = _sparse_attn_reference(q0, kv0, sink0, topk, scale)
                got_ng = _sparse_attn_pytorch(q0, kv0, sink0, topk, scale)
            assert torch.equal(got_ng, ref_ng), f"no-grad mismatch for bsz={bsz}, dtype={dtype}"

            # Grad-enabled forward + backward through gradient-checkpointed chunks.
            q_r, kv_r, s_r = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
            q_t, kv_t, s_t = q0.clone().requires_grad_(True), kv0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
            out_r = _sparse_attn_reference(q_r, kv_r, s_r, topk, scale)
            out_t = _sparse_attn_pytorch(q_t, kv_t, s_t, topk, scale)
            assert torch.equal(out_t.detach(), out_r.detach()), f"grad-enabled forward mismatch for bsz={bsz}, dtype={dtype}"
            (out_r * grad_out).sum().backward()
            (out_t * grad_out).sum().backward()
            atol = 1e-5 if dtype == torch.float32 else 2e-2
            rtol = 1e-4 if dtype == torch.float32 else 2e-2
            assert torch.isfinite(q_t.grad).all() and torch.isfinite(kv_t.grad).all() and torch.isfinite(s_t.grad).all()
            assert torch.allclose(q_t.grad, q_r.grad, atol=atol, rtol=rtol), (
                f"q.grad diff bsz={bsz} dtype={dtype}: max_abs={(q_t.grad - q_r.grad).abs().max().item()}"
            )
            assert torch.allclose(kv_t.grad, kv_r.grad, atol=atol, rtol=rtol), (
                f"kv.grad diff bsz={bsz} dtype={dtype}: max_abs={(kv_t.grad - kv_r.grad).abs().max().item()}"
            )
            assert torch.allclose(s_t.grad, s_r.grad, atol=1e-5, rtol=1e-4), (
                f"sink.grad diff bsz={bsz} dtype={dtype}: got={s_t.grad.tolist()} ref={s_r.grad.tolist()}"
            )

    # Planted-fault control: corrupting a valid index in chunk 2 must break parity.
    g = torch.Generator().manual_seed(99)
    q0 = torch.randn(1, seqlen, n_heads, head_dim, generator=g, dtype=torch.float32)
    kv0 = torch.randn(1, kv_len, head_dim, generator=g, dtype=torch.float32)
    sink0 = torch.randn(n_heads, generator=g, dtype=torch.float32)
    topk = torch.randint(0, kv_len, (1, seqlen, k_sel), generator=g, dtype=torch.int32)
    topk_bad = topk.clone()
    topk_bad[0, _SPARSE_ATTN_Q_CHUNK + 1, 0] = (int(topk_bad[0, _SPARSE_ATTN_Q_CHUNK + 1, 0].item()) + 1) % kv_len
    with torch.no_grad():
        assert not torch.equal(
            _sparse_attn_pytorch(q0, kv0, sink0, topk_bad, scale),
            _sparse_attn_reference(q0, kv0, sink0, topk, scale),
        )


def test_expert_tap_result_consume_bit_exact_and_releases_fp64():
    """ExpertTap.result(consume=True) must match result(consume=False) bit-for-bit on
    every field while releasing the FP64 accumulators immediately to avoid 9+ GiB peaks."""
    import torch.nn as nn
    from fitq.convert.capture import ExpertTap

    class _StubExperts(nn.Module):
        def __init__(self, E: int, I: int, D: int, g: torch.Generator):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, D, generator=g, dtype=torch.float32) * 0.2)
            self.down_proj = nn.Parameter(torch.randn(E, D, I, generator=g, dtype=torch.float32) * 0.2)
            self.act_fn = torch.nn.functional.silu

    g = torch.Generator().manual_seed(777)
    E, I, D, T, K = 4, 8, 16, 12, 2
    ex = _StubExperts(E, I, D, g)
    x = torch.randn(T, D, generator=g, dtype=torch.float32)
    idx = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3]] * 3, dtype=torch.long)
    w = torch.full((T, K), 0.5, dtype=torch.float32)

    tap_keep = ExpertTap(ex, [0, 1, 2, 3], device="cpu")
    tap_cons = ExpertTap(ex, [0, 1, 2, 3], device="cpu")
    tap_keep.feed(x, idx, w)
    tap_cons.feed(x, idx, w)

    ref1 = tap_keep.result()
    ref2 = tap_keep.result()  # consume=False must stay repeatable
    got = tap_cons.result(consume=True)

    for k in ("Hall", "R", "Rd", "Ad", "gbar", "n"):
        assert torch.equal(ref1[k], ref2[k]), f"consume=False changed {k} on repeat call"
        assert torch.equal(got[k], ref1[k]), f"consume=True diverged from consume=False on {k}"
    assert got["ntok"] == ref1["ntok"] and got["experts"] == ref1["experts"]
    # FP64 accumulators must be released immediately by consume=True.
    assert tap_cons.Hall is None and tap_cons.R is None and tap_cons.Rd is None
    assert tap_cons.Ad is None and tap_cons.gsum is None and tap_cons.n is None

    # Planted-fault control: perturbing tap_keep.R changes output vs got.
    tap_keep.R[0, 0, 0] += 1.0
    assert not torch.equal(tap_keep.result()["R"], got["R"])


def test_dsv41_engram_chunked_ple_cache_parity_and_cap():
    """Chunked _fetch_engram_rows_torch + bounded HostTableCache ple_cache with miss
    fallback must match full unchunked fetch bit-for-bit while bounding chunk sizes
    and honoring max_bytes eviction."""
    import numpy as np
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch

    table = np.random.default_rng(42).standard_normal((500, 16), dtype=np.float32)
    hash_grid = np.random.default_rng(7).integers(0, 500, size=(3, 20, 4), dtype=np.int64)
    # Repeat a hot subset so frequency eviction keeps hot rows and evicts cold rows.
    hash_grid[:, :10, :] = hash_grid[:, :10, :] % 20
    fetch_sizes: list[int] = []

    class _StubHasher:
        def hash_layer(self, _ids, _lhi):
            return hash_grid

    arch = object.__new__(DeepSeekV41Arch)
    arch.dtype = torch.bfloat16
    arch.engram_layout = SimpleNamespace(layer_ids=(1,), head_dim=16)
    arch.engram_hasher = _StubHasher()
    arch._engram_row_cache = {}

    def _fake_fetch(_layer_id: int, uniq: np.ndarray) -> np.ndarray:
        fetch_sizes.append(int(uniq.size))
        return table[uniq]

    arch._fetch_engram_rows_np = _fake_fetch

    # Reference: full unchunked gather in BF16.
    ref = torch.from_numpy(table[hash_grid]).to(torch.bfloat16).reshape(3, 20, 4 * 16)

    # 1) Chunked fetch with small chunk_rows=37 must never exceed 37 rows per call and match bit-for-bit.
    uniq_all = np.unique(hash_grid)
    got_chunked = arch._fetch_engram_rows_torch(1, uniq_all, chunk_rows=37)
    assert max(fetch_sizes) <= 37
    assert torch.equal(got_chunked, torch.from_numpy(table[uniq_all]).to(torch.bfloat16))

    # 2) Bounded ple_cache (cap = 20 rows = 640 bytes in BF16) must evict cold rows and recover them via fetch_miss.
    fetch_sizes.clear()
    with arch.ple_cache([1], torch.zeros(3, 20, dtype=torch.int64), max_bytes=20 * 16 * 2):
        cache = arch._engram_row_cache[1]
        assert not cache.exact and cache.keys.size == 20
        got = arch._gather_engram_rows(1, hash_grid)
    assert 1 not in arch._engram_row_cache
    assert torch.equal(got, ref)

    # 2b) Positive sub-row max_bytes (< 1 row = 32 bytes in BF16) must skip caching entirely.
    with arch.ple_cache([1], torch.zeros(3, 20, dtype=torch.int64), max_bytes=1):
        assert 1 not in arch._engram_row_cache
        assert torch.equal(arch._gather_engram_rows(1, hash_grid), ref)

    # 3) Planted-fault control: corrupting a table row must break parity.
    table_bad = table.copy()
    table_bad[int(hash_grid[0, 0, 0]), 0] += 5.0
    arch._fetch_engram_rows_np = lambda _lid, u: table_bad[u]
    assert not torch.equal(arch._gather_engram_rows(1, hash_grid), ref)


def test_dsv41_build_dense_rounding_layer_skips_routed_experts():
    """DeepSeekV41Arch.build_dense_rounding_layer must skip reading/materializing routed
    experts (leaving ffn.experts.* on meta) while materializing all dense/engram weights."""
    from fitq.convert.families.deepseek_v41 import DeepSeekV41Arch, _EngramLayout

    tc = SimpleNamespace(
        hidden_size=16,
        num_hidden_layers=2,
        hc_mult=2,
        hc_sinkhorn_iters=2,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
        num_attention_heads=2,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=2,
        qk_rope_head_dim=4,
        head_dim=12,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=4,
        compress_ratios=[0, 0],
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        swiglu_limit=10.0,
    )
    engram_layout = _EngramLayout(
        max_ngram_size=3, layer_ids=(1,), num_embeddings=(32,),
        primes=(((7, 11), (13, 17)),), n_heads=2, head_dim=4,
    )
    arch = object.__new__(DeepSeekV41Arch)
    arch.tc = tc
    arch.D = 16
    arch.dev = "cpu"
    arch.dtype = torch.bfloat16
    arch.engram_layout = engram_layout
    arch.read_pool = None
    arch.offload_experts = "off"
    arch.layer_prefix = lambda l: f"model.layers.{l}."
    arch.patch_layer = lambda _layer, _l: None

    with torch.device("meta"):
        skel = arch.new_layer(1)

    pfx = "model.layers.1."
    store: dict[str, torch.Tensor] = {}
    g = torch.Generator().manual_seed(123)
    for name, param in skel.named_parameters():
        if name.startswith("ffn.experts.") or name == "ffn.gate.bias_vl":
            continue
        store[pfx + name] = torch.randn(param.shape, generator=g, dtype=torch.float32).to(param.dtype)
    for e in range(tc.n_routed_experts):
        store[f"{pfx}ffn.experts.{e}.w1.weight"] = torch.randn(tc.moe_intermediate_size, tc.hidden_size, generator=g)
        store[f"{pfx}ffn.experts.{e}.w2.weight"] = torch.randn(tc.hidden_size, tc.moe_intermediate_size, generator=g)
        store[f"{pfx}ffn.experts.{e}.w3.weight"] = torch.randn(tc.moe_intermediate_size, tc.hidden_size, generator=g)
    store[f"{pfx}engram.embed.weight"] = torch.zeros(32, 4)

    accessed: list[str] = []

    class _FakeCk:
        def blockfp(self, _k: str):
            return None

        def get(self, k: str) -> torch.Tensor:
            accessed.append(k)
            return store[k]

    arch.ck = _FakeCk()
    arch.layer_names = lambda _l: list(store.keys())

    dense_blk = arch.build_dense_rounding_layer(1)
    assert not any("ffn.experts." in k for k in accessed), f"dense build read routed experts: {accessed}"
    assert not any(k.endswith("engram.embed.weight") for k in accessed)
    assert dense_blk.ffn.experts.gate_up_proj.is_meta and dense_blk.ffn.experts.down_proj.is_meta
    assert not dense_blk.attn.wq_b.weight.is_meta
    assert not dense_blk.engram.wkv.weight.is_meta
    assert torch.equal(dense_blk.attn.wq_b.weight.data, store[f"{pfx}attn.wq_b.weight"].to(torch.bfloat16))
    assert torch.equal(dense_blk.engram.wkv.weight.data, store[f"{pfx}engram.wkv.weight"].to(torch.bfloat16))

    # Planted-fault control: full read_layer (skip_routed_experts=False) must read routed experts.
    accessed.clear()
    raw_full = arch.read_layer(1, skip_routed_experts=False)
    assert any("ffn.experts." in k for k in accessed)
    assert "ffn.experts.gate_up_proj" in raw_full and "ffn.experts.down_proj" in raw_full


def test_subprocess_env_allocator_defaults(monkeypatch):
    """subprocess_env sets Linux CUDA/glibc allocator defaults while preserving overrides and GLIBC_TUNABLES."""
    import os
    import shutil
    import sys
    from fitq.convert.runtime.subprocess_orch import subprocess_env

    for k in ("MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_", "GLIBC_TUNABLES", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    _orig_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: False if str(self) == "/opt/rocm" else _orig_is_dir(self))

    env_linux = subprocess_env({})
    assert env_linux["MALLOC_ARENA_MAX"] == "2"
    assert env_linux["MALLOC_MMAP_THRESHOLD_"] == "131072"
    assert "expandable_segments:True" in env_linux["PYTORCH_CUDA_ALLOC_CONF"]

    # ROCm Linux gets glibc defaults while skipping CUDA-only expandable_segments.
    monkeypatch.setattr(shutil, "which", lambda cmd: "/opt/rocm/bin/hipcc" if cmd == "hipcc" else None)
    env_rocm = subprocess_env({})
    assert env_rocm["MALLOC_ARENA_MAX"] == "2"
    assert env_rocm["MALLOC_MMAP_THRESHOLD_"] == "131072"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env_rocm

    # GLIBC_TUNABLES skips legacy MALLOC_* defaults to avoid precedence conflicts.
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    env_tun = subprocess_env({"GLIBC_TUNABLES": "glibc.malloc.arena_max=4"})
    assert "MALLOC_ARENA_MAX" not in env_tun
    assert "MALLOC_MMAP_THRESHOLD_" not in env_tun

    # Collision check: both inherited os.environ keys overridden by extra_env without mutating parent env.
    monkeypatch.setenv("MALLOC_ARENA_MAX", "8")
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "65536")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    env_col = subprocess_env({
        "MALLOC_ARENA_MAX": "4",
        "MALLOC_MMAP_THRESHOLD_": "262144",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
    })
    assert env_col["MALLOC_ARENA_MAX"] == "4"
    assert env_col["MALLOC_MMAP_THRESHOLD_"] == "262144"
    assert env_col["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
    assert os.environ["MALLOC_ARENA_MAX"] == "8"
    assert os.environ["MALLOC_MMAP_THRESHOLD_"] == "65536"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:64"

    # Negative control: non-Linux must not inject any Linux-only allocator vars.
    for k in ("MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    env_mac = subprocess_env({})
    assert "MALLOC_ARENA_MAX" not in env_mac
    assert "MALLOC_MMAP_THRESHOLD_" not in env_mac
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env_mac


def test_trim_host_heap_binding_and_gc_gate(monkeypatch):
    """trim_host_heap binds and caches malloc_trim once on Linux, handles missing symbol/OSError/non-Linux
    cleanly, and free_cuda_mem invokes it only when collect_gc=True."""
    import ctypes
    import platform
    import sys
    from fitq.convert import runner

    orig_platform = sys.platform
    cdll_calls: list = []
    trim_pads: list[int] = []
    ret_seq = iter([1, 0])

    class _FakeTrim:
        def __init__(self):
            self.argtypes = None
            self.restype = None

        def __call__(self, pad: int) -> int:
            trim_pads.append(pad)
            return next(ret_seq)

    fake_trim = _FakeTrim()

    class _FakeLib:
        malloc_trim = fake_trim

    def _fake_cdll(name):
        cdll_calls.append(name)
        return _FakeLib()

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", runner._MALLOC_TRIM_UNSET)
    assert runner.trim_host_heap() is True
    assert runner.trim_host_heap() is False
    assert cdll_calls == [None]
    assert fake_trim.argtypes == [ctypes.c_size_t]
    assert fake_trim.restype is ctypes.c_int
    assert trim_pads == [0, 0]

    # Missing symbol (AttributeError, e.g. musl) caches None after one lookup.
    cdll_calls.clear()
    monkeypatch.setattr(ctypes, "CDLL", lambda name: (cdll_calls.append(name), object())[1])
    monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", runner._MALLOC_TRIM_UNSET)
    assert runner.trim_host_heap() is False
    assert runner.trim_host_heap() is False
    assert cdll_calls == [None]

    # OSError loading process library caches None after one lookup.
    cdll_calls.clear()

    def _raise_oserror(name):
        cdll_calls.append(name)
        raise OSError("dlopen failed")

    monkeypatch.setattr(ctypes, "CDLL", _raise_oserror)
    monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", runner._MALLOC_TRIM_UNSET)
    assert runner.trim_host_heap() is False
    assert runner.trim_host_heap() is False
    assert cdll_calls == [None]

    # Non-Linux skips CDLL resolution entirely.
    cdll_calls.clear()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", runner._MALLOC_TRIM_UNSET)
    assert runner.trim_host_heap() is False
    assert cdll_calls == []

    # free_cuda_mem trims only when collect_gc=True.
    gc_pads: list[int] = []
    monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", lambda pad: (gc_pads.append(pad), 1)[1])
    runner.free_cuda_mem(torch.device("cpu"), collect_gc=False)
    assert gc_pads == []
    runner.free_cuda_mem(torch.device("cpu"), collect_gc=True)
    assert gc_pads == [0]

    # Native glibc check: restore real CDLL/platform and require callable symbol binding (fails on symbol typo).
    monkeypatch.undo()
    if orig_platform == "linux" and platform.libc_ver()[0] == "glibc":
        monkeypatch.setattr(runner, "_MALLOC_TRIM_FN", runner._MALLOC_TRIM_UNSET)
        runner.trim_host_heap()
        assert callable(runner._MALLOC_TRIM_FN)
