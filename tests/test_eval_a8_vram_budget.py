# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for layer-aware eval pin_budget, byte-capped packed expert decoding, and host-RAM-gated A8 lo fallback."""
from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn as nn

from fitq.convert.a8 import a8_matmul_hilo, bind_a8_experts, quantize_activation_a8
from fitq.convert.runner import same_device
from fitq.eval import _run_eval_passes
from fitq.eval_text import EvalError
from fitq.eval_weights import (
    _A8_EXPERT_LO_HOST_RESERVE_BYTES,
    _allocate_expert_lo_pair,
    _decode_packed_batch_tensors,
    compute_eval_pin_budget,
    estimate_max_layer_vram_bytes,
    has_cpu_a8_lo,
)
from fitq import eval_weights as ew_mod
from fitq.format.codes import CodeChoice
from fitq.format.container import DirectWriter, NAMES_01, PackedTensor, Plain8Tensor, SignVector, write as write_fitq
from fitq.format.hadamard import RHT
from fitq.format.header import states_from_symbols
from fitq.format.reader import HxFile


def test_estimate_max_layer_vram_and_pin_budget_thresholds(monkeypatch):
    """Header estimator doubles A8-split matrices/banks, skips non-decoder/tables, and preserves <40 GiB cards."""
    tensors = {
        "model.embed_tokens.weight": {"layer": -1, "kind": "int8row", "role": "embedding", "shape": [129280, 5120]},
        "model.layers.1.engram.embed.weight": {"layer": 1, "kind": "packedrow", "role": "table", "shape": [384000000, 256]},
        "L0.in.gate_up": {"layer": 0, "kind": "signs", "role": "signs", "shape": [5120]},
        "model.layers.0.exact_norm": {"layer": 0, "kind": "exact", "role": "norm", "shape": [1024, 256]},
    }
    for e in range(384):
        tensors[f"model.layers.0.mlp.experts.{e}.gate_up"] = {
            "layer": 0, "kind": "packed", "role": "experts", "shape": [4608, 5120], "rot_in": 128,
        }
        tensors[f"model.layers.0.mlp.experts.{e}.down"] = {
            "layer": 0, "kind": "packed", "role": "experts", "shape": [5120, 2304], "rot_in": 128,
        }
    hx_large = SimpleNamespace(tensors=tensors, skipped=())

    est_a16 = estimate_max_layer_vram_bytes(hx_large, 2, activation="a16", dt=torch.bfloat16)
    est_a8 = estimate_max_layer_vram_bytes(hx_large, 2, activation="a8", dt=torch.bfloat16)
    exact_bytes = 1024 * 256 * 2
    expert_bf16 = 384 * (4608 * 5120 + 5120 * 2304) * 2
    assert est_a16 == expert_bf16 + exact_bytes
    assert est_a8 == 2 * expert_bf16 + exact_bytes

    # Mixed rotated/unrotated expert bank counts the entire bank if any expert needs A8 split
    mixed_tensors = {
        "e0.gu": {"layer": 0, "kind": "packed", "role": "experts", "shape": [64, 64], "rot_in": 16},
        "e1.gu": {"layer": 0, "kind": "packed", "role": "experts", "shape": [64, 64], "rot_in": 1},
        "e0.dn": {"layer": 0, "kind": "packed", "role": "experts", "shape": [64, 64], "rot_in": 1},
        "e1.dn": {"layer": 0, "kind": "packed", "role": "experts", "shape": [64, 64], "rot_in": 1},
    }
    hx_mixed = SimpleNamespace(
        tensors=mixed_tensors,
        skipped=(),
        _experts={0: {0: {"gate_up": "e0.gu", "down": "e0.dn"}, 1: {"gate_up": "e1.gu", "down": "e1.dn"}}},
    )
    one_mat = 64 * 64 * 2
    # gate_up bank (2 matrices) doubled -> 4*one_mat; down bank (unrotated) -> 2*one_mat; total = 6*one_mat
    assert estimate_max_layer_vram_bytes(hx_mixed, 2, activation="a8", dt=torch.bfloat16) == 6 * one_mat

    # 62 GiB free on a 64 GiB card: reserve = 50.625 + 10 = 60.625 GiB -> leaves only ~1.375 GiB
    assert compute_eval_pin_budget(62 << 30, est_a8) < (2 << 30)
    assert compute_eval_pin_budget(60 << 30, est_a8) == 0

    # Small model (1.5 GiB layer) keeps the existing 24 GiB reserve on >= 40 GiB GPUs, including exact 40 GiB boundary
    small_vram = int(1.5 * (1 << 30))
    assert compute_eval_pin_budget(64 << 30, small_vram) == int((64 << 30) * 0.40)
    assert compute_eval_pin_budget(40 << 30, small_vram) == (16 << 30)
    assert compute_eval_pin_budget(40 << 30, 20 << 30) == (10 << 30)

    # < 40 GiB GPU (24 GiB and 40 GiB - 1 B) applies 15% cap and proportional reserve
    monkeypatch.setattr(ew_mod, "proportional_vram_reserve_gib", lambda _dev, max_gib=6.0, frac=0.15: 24.0 * frac)
    assert compute_eval_pin_budget(24 << 30, small_vram) == int((24 << 30) * 0.15)
    assert compute_eval_pin_budget((40 << 30) - 1, small_vram) == int(((40 << 30) - 1) * 0.15)
    assert compute_eval_pin_budget(24 << 30, 20 << 30) < (1 << 30)


def test_decode_packed_batch_tensors_byte_cap_bit_exact_and_distinct_chunks(tmp_path: Path, monkeypatch):
    """Byte-capped _decode_packed_batch_tensors reduces chunk size cleanly while remaining bit-identical."""
    names = NAMES_01
    choice = CodeChoice("t4", "1x")
    N, K = 64, 64
    n_experts = 6
    g = torch.Generator().manual_seed(77)

    def _rand_states(n_tiles: int) -> torch.Tensor:
        n_st = 256 // choice.V
        csym = torch.randint(0, 1 << choice.pm.kS_c, (n_tiles, n_st), generator=g, dtype=torch.int64)
        coarse = states_from_symbols(csym, choice.pm.kS_c, choice.L)
        f_lanes = torch.randint(0, 1 << choice.pm.f_bits, (n_tiles, n_st, 4), generator=g, dtype=torch.int64)
        fp = f_lanes[..., 0] | (f_lanes[..., 1] << 4) | (f_lanes[..., 2] << 8) | (f_lanes[..., 3] << 12)
        return coarse | (fp << 32)

    fitq_p = tmp_path / "experts.fitq"
    dw = DirectWriter(fitq_p, names)
    items: list[tuple[int, str]] = []
    recs = []
    n_tiles = (N // 16) * (K // 16)
    for e in range(n_experts):
        tn = f"model.language_model.layers.0.proj_{e}.weight"
        st = _rand_states(n_tiles).reshape(N // 16, K // 16, 256 // choice.V)
        s_row = torch.linspace(0.5, 1.5, N, dtype=torch.float16)
        rec = PackedTensor(
            name=tn, layer=0, shape=(N, K), code=choice.describe(),
            states=st, s_row=s_row, sign_in=None, rot_in=1, out_neg=None, rot_out=1, role="experts",
        )
        recs.append(rec)
        items.append((e, tn))
        dw.plan(rec)
    dw.begin({"partial": None, "snapshot": "1.0", "names": names.as_dict(), "source_files": {}})
    for rec in recs:
        dw.put(rec)
    dw.finish()

    with HxFile(fitq_p, device="cpu") as hx:
        ref_batches = list(_decode_packed_batch_tensors(hx, items, device=torch.device("cpu"), chunk=32))
        assert [len(sub) for sub, _ in ref_batches] == [6]
        ref_all = ref_batches[0][1]

        monkeypatch.setattr(ew_mod, "_DECODE_BATCH_Q_MAX_BYTES", N * K * 8 * 2)
        capped_batches = list(_decode_packed_batch_tensors(hx, items, device=torch.device("cpu"), chunk=32))
        assert [len(sub) for sub, _ in capped_batches] == [2, 2, 2]
        got_all = torch.cat([w for _, w in capped_batches], dim=0)
        assert torch.equal(ref_all, got_all)


def test_allocate_expert_lo_pair_host_ram_gate_and_oom_recovery(monkeypatch):
    """_allocate_expert_lo_pair honors bank need flags, multi-shard baseline RAM, GPU retry, and OOM recovery."""
    # 1. Independent BF16 predicates & need_gu / need_dn flags
    p_fp32 = nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.bfloat16))
    gu_lo, dn_lo = _allocate_expert_lo_pair(p_fp32, p_bf16, use_a8=True, layer_idx=0)
    assert gu_lo is None and dn_lo is not None and dn_lo.dtype == torch.bfloat16 and dn_lo.device.type == "cpu"
    assert _allocate_expert_lo_pair(p_bf16, p_bf16, use_a8=False, layer_idx=0) == (None, None)

    class _FakeCudaParam:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.device = SimpleNamespace(type="cuda")
            self.data = torch.zeros(shape, dtype=dtype)

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return 2

    fp_gu = _FakeCudaParam((4, 32, 32), torch.bfloat16)
    fp_dn = _FakeCudaParam((4, 32, 32), torch.bfloat16)
    one_bank = fp_gu.numel() * 2
    lo_bytes = 2 * one_bank
    res = _A8_EXPERT_LO_HOST_RESERVE_BYTES

    monkeypatch.setattr(ew_mod, "proportional_vram_reserve_gib", lambda _d, max_gib=8.0, frac=0.15: 1.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(ew_mod, "free_vram_bytes", lambda _d: 0)

    # Unrotated banks (need_gu=False, need_dn=False) allocate nothing even at zero VRAM and zero RAM
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: 0)
    assert _allocate_expert_lo_pair(
        fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4, need_gu=False, need_dn=False,
    ) == (None, None)

    # Single rotated bank fits tight RAM where two banks would fail
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: res + one_bank)
    g_one, d_one = _allocate_expert_lo_pair(
        fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=1, need_gu=True, need_dn=False,
    )
    assert g_one is not None and d_one is None and g_one.device.type == "cpu"

    # Shard control: at 8 GiB + 2 * lo_bytes, 1 shard succeeds while 4 shards raise EvalError
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: res + 2 * lo_bytes)
    g1, d1 = _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=1)
    assert g1 is not None and d1 is not None and g1.device.type == "cpu"
    with pytest.raises(EvalError, match="insufficient host RAM"):
        _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4)

    # Progressive 4-shard fallback with pre-loop baseline RAM: available RAM drops by lo_bytes per shard
    start_ram = res + 4 * lo_bytes + 4096
    cur = {"ram": start_ram}
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: cur["ram"])
    for _shard in range(4):
        gs, ds = _allocate_expert_lo_pair(
            fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4, start_host_ram=start_ram,
        )
        assert gs is not None and ds is not None and gs.device.type == "cpu"
        cur["ram"] -= lo_bytes
    # Insufficient baseline RAM rejects immediately even if current RAM > 1 shard
    with pytest.raises(EvalError, match="baseline available"):
        _allocate_expert_lo_pair(
            fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4, start_host_ram=res + 3 * lo_bytes,
        )

    # GPU retry when lo_bytes <= free_v < lo_bytes + headroom and host RAM is short
    monkeypatch.setattr(ew_mod, "free_vram_bytes", lambda _d: lo_bytes + (1 << 20))
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: 1 << 20)
    gpu_calls = {"n": 0}
    real_zeros_like = torch.zeros_like

    def _track_gpu(t, *args, **kwargs):
        gpu_calls["n"] += 1
        return real_zeros_like(t, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", _track_gpu)
    g_fit, d_fit = _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=1)
    assert gpu_calls["n"] == 2 and g_fit is not None and d_fit is not None

    # If that GPU retry also OOMs under tight host RAM, EvalError includes headroom
    def _always_oom(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(torch, "zeros_like", _always_oom)
    with pytest.raises(EvalError, match="headroom"):
        _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=1)

    # VRAM looks sufficient, second GPU allocation OOMs -> recovers to CPU when host RAM fits
    monkeypatch.setattr(ew_mod, "free_vram_bytes", lambda _d: lo_bytes + (4 << 30))
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: 64 << 30)
    calls = {"n": 0}

    def _oom_on_second(t, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM on dn_lo")
        return real_zeros_like(t, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", _oom_on_second)
    g_rec, d_rec = _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=2)
    assert calls["n"] == 2 and g_rec is not None and d_rec is not None
    assert g_rec.device.type == "cpu" and d_rec.device.type == "cpu"


def test_has_cpu_a8_lo_guard_and_a8_expert_residual_reference():
    """has_cpu_a8_lo detects mixed CUDA-weight / CPU-lo layers and bind_a8_experts applies lo residuals."""
    class _ExMod(nn.Module):
        def __init__(self, w_gu: torch.Tensor, w_dn: torch.Tensor):
            super().__init__()
            self.num_experts = int(w_gu.shape[0])
            self.gate_up_proj = nn.Parameter(w_gu.clone())
            self.down_proj = nn.Parameter(w_dn.clone())
            self.act_fn = nn.SiLU()

    g = torch.Generator().manual_seed(19)
    w_gu = torch.randn(2, 32, 16, generator=g, dtype=torch.bfloat16) * 0.2
    w_dn = torch.randn(2, 16, 16, generator=g, dtype=torch.bfloat16) * 0.2
    gu_lo = torch.randn(2, 32, 16, generator=g, dtype=torch.bfloat16) * 0.05
    dn_lo = torch.randn(2, 16, 16, generator=g, dtype=torch.bfloat16) * 0.05

    ex_with_lo = _ExMod(w_gu, w_dn)
    ex_no_lo = _ExMod(w_gu, w_dn)
    arch = SimpleNamespace(experts=lambda lyr: lyr)
    assert has_cpu_a8_lo(arch, ex_with_lo) is False

    fake_ex = SimpleNamespace(
        gate_up_proj=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        _fitq_gu_lo=torch.zeros(1),
        _fitq_dn_lo=None,
    )
    assert has_cpu_a8_lo(arch, fake_ex) is True

    u_gu = RHT.from_signs(torch.randint(0, 2, (16,), generator=g).bool(), 16, device=torch.device("cpu"))
    u_dn = RHT.from_signs(torch.randint(0, 2, (16,), generator=g).bool(), 16, device=torch.device("cpu"))
    x = torch.randn(6, 16, generator=g, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0], [0, 1]], dtype=torch.long)
    wts = torch.full((6, 2), 0.5, dtype=torch.bfloat16)

    bind_a8_experts(ex_with_lo, [u_gu, u_gu], [u_dn, u_dn], u_gu, gu_lo=gu_lo, dn_lo=dn_lo)
    bind_a8_experts(ex_no_lo, [u_gu, u_gu], [u_dn, u_dn], u_gu, gu_lo=None, dn_lo=None)
    y_with_lo = ex_with_lo(x, idx, wts)
    y_no_lo = ex_no_lo(x, idx, wts)

    # Independent reference using explicit quantize_activation_a8 + a8_matmul_hilo with hi + lo
    ref = torch.zeros_like(x, dtype=torch.float32)
    a_gu_all, s_gu_all = quantize_activation_a8(x, u_gu)
    for e in range(2):
        tok_idx, slot_idx = torch.where(idx == e)
        h_gu = a8_matmul_hilo(a_gu_all[tok_idx], w_gu[e], gu_lo[e], s_gu_all[tok_idx]).to(x.dtype)
        gate, up = h_gu.chunk(2, dim=-1)
        mid = nn.functional.silu(gate) * up
        a_dn, s_dn = quantize_activation_a8(mid, u_dn)
        h_dn = a8_matmul_hilo(a_dn, w_dn[e], dn_lo[e], s_dn).to(x.dtype)
        ref.index_add_(0, tok_idx, h_dn.float() * wts[tok_idx, slot_idx].float().unsqueeze(-1))
    ref = ref.to(x.dtype)

    assert torch.equal(y_with_lo, ref)
    # Planted-fault control: omitting lo residuals must change the output
    assert not torch.equal(y_with_lo, y_no_lo)


def test_same_device_and_optional_pass_oom_releases_orig_hidden():
    """same_device matches unindexed cuda with cuda:0, and dropping an optional pass releases its orig_h storage."""
    assert same_device(torch.device("cuda:0"), torch.device("cuda")) is True
    assert same_device(torch.device("cuda:1"), torch.device("cuda:0")) is False
    assert same_device(torch.device("cpu"), torch.device("cuda")) is False

    # Two-pass fused eval where pass 1 (allow_oom=True) OOMs in layer 0: verify its orig_h is freed before layer 1
    pass1_orig_ref: list[weakref.ReferenceType[torch.Tensor]] = []
    pass1_alive_at_layer1: list[bool] = []

    class _DummyLayer(nn.Module):
        def __init__(self, li: int):
            super().__init__()
            self.li = li
            self.w = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))

        def forward(self, h, *_args, **_kwargs):
            if self.li == 0 and h.shape[1] == 6:
                raise torch.cuda.OutOfMemoryError("forced optional-pass OOM")
            return h

    class _DummyArch:
        dev = torch.device("cpu")
        dtype = torch.bfloat16
        D = 4
        W = 4
        n_layers = 2
        tied = True
        head_name = "lm_head.weight"
        embed_w = torch.randn(16, 4, dtype=torch.bfloat16)

        def embed(self, ids):
            return self.embed_w[ids].clone()

        def build_layer(self, li: int):
            if li == 1:
                gc.collect()
                pass1_alive_at_layer1.append(pass1_orig_ref[0]() is not None)
            return _DummyLayer(li)

        def run_layer(self, layer, li, h, ids):
            if li == 0 and h.shape[1] == 6 and not pass1_orig_ref:
                pass1_orig_ref.append(weakref.ref(h._base if h._base is not None else h))
            return layer(h)

        def final(self, h, _ids=None):
            return h

        def head_weight(self):
            return self.embed_w

        def logits(self, h, head_w):
            return h.float() @ head_w.float().T

    hx = SimpleNamespace(tensors={}, skipped=(), _experts={})
    ids0 = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)
    ids1 = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=torch.long)
    passes = [
        {
            "ids": ids0, "score_mask": torch.ones(2, 3, dtype=torch.bool),
            "batch_size": 2, "text_info": {"rows": 2, "seq_len": 4, "scored_tokens": 6, "total_valid_tokens": 6, "score_tokens_mode": "all"},
            "allow_oom": False, "teacher_noise": True, "teacher_noise_rows": 2,
        },
        {
            "ids": ids1, "score_mask": torch.ones(2, 5, dtype=torch.bool),
            "batch_size": 2, "text_info": {"rows": 2, "seq_len": 6, "scored_tokens": 10, "total_valid_tokens": 10, "score_tokens_mode": "all"},
            "allow_oom": True, "teacher_noise": True, "teacher_noise_rows": 2,
        },
    ]
    res = _run_eval_passes(
        _DummyArch(), hx, {},
        pass_specs=passes, takes_app=False, schedule=[(0, 0), (1, 0)],
        logit_chunk=64, activation="a16", sim_tp=1,
        dev=torch.device("cpu"), dt=torch.bfloat16, dtype="bf16", quiet=True,
    )
    assert res[0] is not None and res[1] is None
    assert pass1_orig_ref and pass1_alive_at_layer1 == [False]


def test_estimate_max_layer_vram_real_hxfile_routed_experts(tmp_path: Path):
    """Real HxFile._index() dict-keyed _experts[layer] works without TypeError and applies mixed-bank doubling."""
    N, K = 32, 32
    u8 = torch.full((N, K), 128, dtype=torch.uint8)
    s_row = torch.ones(N, dtype=torch.float16)
    records = [
        SignVector(key="L0.in.mlp.experts.0.gate_up", neg=torch.zeros(K, dtype=torch.bool), block=16),
        Plain8Tensor(
            name="model.layers.0.mlp.experts.0.gate_up", layer=0, shape=(N, K),
            u8=u8, s_row=s_row, sign_in="L0.in.mlp.experts.0.gate_up", rot_in=16, out_neg=None, rot_out=1,
        ),
        Plain8Tensor(
            name="model.layers.0.mlp.experts.1.gate_up", layer=0, shape=(N, K),
            u8=u8, s_row=s_row, sign_in=None, rot_in=1, out_neg=None, rot_out=1,
        ),
        Plain8Tensor(
            name="model.layers.0.mlp.experts.0.down", layer=0, shape=(N, K),
            u8=u8, s_row=s_row, sign_in=None, rot_in=1, out_neg=None, rot_out=1,
        ),
        Plain8Tensor(
            name="model.layers.0.mlp.experts.1.down", layer=0, shape=(N, K),
            u8=u8, s_row=s_row, sign_in=None, rot_in=1, out_neg=None, rot_out=1,
        ),
    ]
    fitq_path = tmp_path / "moe_real_index.fitq"
    meta = {
        "snapshot": "1.0",
        "partial": None,
        "source_files": {},
        "names": {
            "layers": "model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
    }
    write_fitq(str(fitq_path), records, meta)

    one_mat = N * K * 2
    with HxFile(fitq_path, device="cpu") as hx:
        assert 0 in hx._experts and isinstance(hx._experts[0], dict)
        assert set(hx._experts[0].keys()) == {0, 1}
        # gate_up bank has e0 rotated (rot_in=16) and e1 unrotated -> entire bank doubles (4*one_mat)
        # down bank has neither rotated -> 2*one_mat; total = 6*one_mat (not 5*one_mat)
        assert estimate_max_layer_vram_bytes(hx, 2, activation="a8", dt=torch.bfloat16) == 6 * one_mat
        assert estimate_max_layer_vram_bytes(hx, 2, activation="a16", dt=torch.bfloat16) == 4 * one_mat
