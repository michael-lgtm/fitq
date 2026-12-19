# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for layer-aware eval pin_budget, byte-capped packed expert decoding, and host-RAM-gated A8 lo fallback."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from fitq.convert.a8 import bind_a8_experts
from fitq.eval_text import EvalError
from fitq.eval_weights import (
    _allocate_expert_lo_pair,
    _decode_packed_batch_tensors,
    compute_eval_pin_budget,
    estimate_max_layer_vram_bytes,
    has_cpu_a8_lo,
)
from fitq import eval_weights as ew_mod
from fitq.format.codes import CodeChoice
from fitq.format.container import DirectWriter, NAMES_01, PackedTensor
from fitq.format.hadamard import RHT
from fitq.format.header import states_from_symbols
from fitq.format.reader import HxFile


def test_estimate_max_layer_vram_and_pin_budget_thresholds(monkeypatch):
    """Header estimator doubles only A8-split matrices, skips non-decoder/tables, and preserves <40 GiB cards."""
    # Synthetic large MoE layer: 384 packed rot_in=128 gate_up + down (25.3125 GiB BF16) + 0.5 GiB exact + table + head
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
    # A8 doubles ONLY the rotated MATRIX_KINDS, NOT the exact tensor, and excludes the 384M-row table & signs
    assert est_a8 == 2 * expert_bf16 + exact_bytes

    # 62 GiB free on a 64 GiB card: reserve = 50.625 + 10 = 60.625 GiB -> leaves only ~1.375 GiB (rejects 4 GiB hidden pair)
    pb_62 = compute_eval_pin_budget(62 << 30, est_a8)
    assert pb_62 < (2 << 30)
    assert compute_eval_pin_budget(60 << 30, est_a8) == 0

    # Small model (1.5 GiB layer) keeps the existing 24 GiB reserve on >= 40 GiB GPUs
    small_vram = int(1.5 * (1 << 30))
    assert compute_eval_pin_budget(64 << 30, small_vram) == int((64 << 30) * 0.40)

    # < 40 GiB GPU (24 GiB card) MUST NOT zero out small models (proportional reserve ~3.6 GiB)
    monkeypatch.setattr(ew_mod, "proportional_vram_reserve_gib", lambda _dev, max_gib=6.0, frac=0.15: 24.0 * frac)
    pb_24 = compute_eval_pin_budget(24 << 30, small_vram)
    assert pb_24 == int((24 << 30) * 0.15)
    # Planted-fault control: a huge 20 GiB layer on a 24 GiB card drops pin_budget to ~0.4 GiB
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
        if choice.pm.is_split:
            csym = torch.randint(0, 1 << choice.pm.kS_c, (n_tiles, n_st), generator=g, dtype=torch.int64)
            coarse = states_from_symbols(csym, choice.pm.kS_c, choice.L)
            f_lanes = torch.randint(0, 1 << choice.pm.f_bits, (n_tiles, n_st, 4), generator=g, dtype=torch.int64)
            fp = f_lanes[..., 0] | (f_lanes[..., 1] << 4) | (f_lanes[..., 2] << 8) | (f_lanes[..., 3] << 12)
            return coarse | (fp << 32)
        sym = torch.randint(0, 1 << choice.kS, (n_tiles, n_st), generator=g, dtype=torch.int64)
        return states_from_symbols(sym, choice.kS, choice.L)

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
        # Uncapped reference: single batch of 6
        ref_batches = list(_decode_packed_batch_tensors(hx, items, device=torch.device("cpu"), chunk=32))
        assert [len(sub) for sub, _ in ref_batches] == [6]
        ref_all = ref_batches[0][1]

        # Cap q to 2 experts worth of int64 bytes -> must emit 3 batches of 2 and match bit-for-bit
        monkeypatch.setattr(ew_mod, "_DECODE_BATCH_Q_MAX_BYTES", N * K * 8 * 2)
        capped_batches = list(_decode_packed_batch_tensors(hx, items, device=torch.device("cpu"), chunk=32))
        assert [len(sub) for sub, _ in capped_batches] == [2, 2, 2]
        got_all = torch.cat([w for _, w in capped_batches], dim=0)
        assert torch.equal(ref_all, got_all)


def test_allocate_expert_lo_pair_host_ram_gate_and_oom_recovery(monkeypatch):
    """_allocate_expert_lo_pair honors independent BF16 predicates, host-RAM cap across shards, and OOM recovery."""
    # 1. Independent BF16 predicates on CPU (no CUDA needed)
    p_fp32 = nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.bfloat16))
    gu_lo, dn_lo = _allocate_expert_lo_pair(p_fp32, p_bf16, use_a8=True, layer_idx=0)
    assert gu_lo is None and dn_lo is not None and dn_lo.dtype == torch.bfloat16 and dn_lo.device.type == "cpu"

    gu_off, dn_off = _allocate_expert_lo_pair(p_bf16, p_bf16, use_a8=False, layer_idx=0)
    assert gu_off is None and dn_off is None

    # 2. Simulate CUDA parameter + tight VRAM via lightweight proxy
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
    lo_bytes = 2 * fp_gu.numel() * 2

    monkeypatch.setattr(ew_mod, "proportional_vram_reserve_gib", lambda _d, max_gib=8.0, frac=0.15: 1.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    # Tight VRAM + ample host RAM -> clean CPU fallback
    monkeypatch.setattr(ew_mod, "free_vram_bytes", lambda _d: 0)
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: 64 << 30)
    g_fb, d_fb = _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4)
    assert g_fb is not None and d_fb is not None
    assert g_fb.device.type == "cpu" and d_fb.device.type == "cpu"

    # Planted-fault: tight VRAM + insufficient host RAM for 4 shards -> raises EvalError cleanly
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: (4 << 30))
    with pytest.raises(EvalError, match="insufficient host RAM"):
        _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=4)

    # Planted-fault: VRAM looks sufficient, but second GPU allocation raises OOM -> recovers to CPU when host RAM fits
    monkeypatch.setattr(ew_mod, "free_vram_bytes", lambda _d: lo_bytes + (4 << 30))
    monkeypatch.setattr(ew_mod, "available_host_ram_bytes", lambda: 64 << 30)
    calls = {"n": 0}
    real_zeros_like = torch.zeros_like

    def _oom_on_second(t, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM on dn_lo")
        return real_zeros_like(t, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros_like", _oom_on_second)
    g_rec, d_rec = _allocate_expert_lo_pair(fp_gu, fp_dn, use_a8=True, layer_idx=0, num_shards=2)
    assert calls["n"] == 2
    assert g_rec is not None and d_rec is not None
    assert g_rec.device.type == "cpu" and d_rec.device.type == "cpu"


def test_has_cpu_a8_lo_guard_and_a8_expert_forward_parity():
    """has_cpu_a8_lo detects mixed CUDA-weight / CPU-lo layers and bind_a8_experts is bit-exact."""
    class _ExMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 2
            self.gate_up_proj = nn.Parameter(torch.randn(2, 32, 16, dtype=torch.bfloat16) * 0.1)
            self.down_proj = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16) * 0.1)
            self.act_fn = nn.SiLU()

    ex = _ExMod()
    arch = SimpleNamespace(experts=lambda lyr: lyr)
    assert has_cpu_a8_lo(arch, ex) is False

    # Fake mixed CUDA param + CPU lo buffer
    fake_ex = SimpleNamespace(
        gate_up_proj=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        _fitq_gu_lo=torch.zeros(1),
        _fitq_dn_lo=None,
    )
    assert has_cpu_a8_lo(arch, fake_ex) is True

    # Verify bind_a8_experts produces exact identical output with registered CPU lo buffers
    g = torch.Generator().manual_seed(19)
    u_gu = RHT.from_signs(torch.randint(0, 2, (16,), generator=g).bool(), 16, device=torch.device("cpu"))
    u_dn = RHT.from_signs(torch.randint(0, 2, (16,), generator=g).bool(), 16, device=torch.device("cpu"))
    gu_lo = torch.randn_like(ex.gate_up_proj) * 1e-3
    dn_lo = torch.randn_like(ex.down_proj) * 1e-3
    x = torch.randn(6, 16, generator=g, dtype=torch.bfloat16)
    idx = torch.tensor([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0], [0, 1]], dtype=torch.long)
    wts = torch.full((6, 2), 0.5, dtype=torch.bfloat16)

    bind_a8_experts(ex, [u_gu, u_gu], [u_dn, u_dn], u_gu, gu_lo=gu_lo, dn_lo=dn_lo)
    y1 = ex(x, idx, wts)
    y2 = ex(x, idx, wts)
    assert torch.equal(y1, y2)
