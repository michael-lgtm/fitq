# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""CPU tests and planted-fault controls for MoE + MLA drafter conversion in ``fitq drafter``."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fitq import verify
from fitq.convert import drafter as fitq_drafter
from fitq.format import container as hx
from fitq.format.records import ExactTensor
from tests.test_deepseek_v41_family import _pack_fp8_e8m0_2d, _pack_mxfp4_i8


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item())


def _write_target(path: Path, cfg_bytes: bytes, model_type: str = "deepseek_v41") -> Path:
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    names = {
        "layers": "layers.",
        "experts": "ffn.experts",
        "embedding": "embed.weight",
        "head": "head.weight",
    }
    hx.write(
        path,
        [ExactTensor(name="head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
        {
            "snapshot": "1.0",
            "partial": None,
            "names": names,
            "model": {"model_type": model_type, "config_sha256": cfg_sha},
        },
        spool_dir=path.parent,
    )
    return path


def _make_dsv41_mtp_source(
    src_dir: Path,
    *,
    n_mtp: int = 2,
    D: int = 128,
    I: int = 192,
    E: int = 3,
    q_lora: int = 64,
    head_dim: int = 64,
    heads: int = 8,
    o_groups: int = 4,
    o_lora: int = 64,
    vocab: int = 64,
    markov_rank: int = 16,
    quantized_src: bool = True,
    seed: int = 17,
) -> tuple[Path, dict[str, torch.Tensor], bytes]:
    """Create a synthetic DeepSeek-V4.1 checkpoint with ``mtp.{0..n_mtp-1}`` DSpark layers."""
    src_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "hidden_size": D,
            "moe_intermediate_size": I,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "head_dim": head_dim,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "n_routed_experts": E,
            "n_shared_experts": 1,
            "hc_mult": 4,
            "num_nextn_predict_layers": n_mtp,
            "dspark_n_routed_experts": E,
            "dspark_num_experts_per_tok": 2,
            "dspark_markov_rank": markov_rank,
            "dspark_target_layer_ids": [0],
        },
    }
    cfg_bytes = json.dumps(cfg).encode("utf-8")
    (src_dir / "config.json").write_bytes(cfg_bytes)

    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    refs: dict[str, torch.Tensor] = {}

    def _put_fp8(base: str, shape: tuple[int, int]) -> None:
        w = torch.randn(shape, generator=g, dtype=torch.float32) * 0.08
        if quantized_src:
            q, s = _pack_fp8_e8m0_2d(w)
            tensors[base + ".weight"] = q
            tensors[base + ".scale"] = s
            refs[base + ".weight"] = w
        else:
            tensors[base + ".weight"] = w.to(torch.bfloat16)
            refs[base + ".weight"] = tensors[base + ".weight"].float()

    def _put_mxfp4(base: str, shape: tuple[int, int]) -> None:
        w = torch.randn(shape, generator=g, dtype=torch.float32) * 0.08
        if quantized_src:
            q, s = _pack_mxfp4_i8(w)
            tensors[base + ".weight"] = q
            tensors[base + ".scale"] = s
            refs[base + ".weight"] = w
        else:
            tensors[base + ".weight"] = w.to(torch.bfloat16)
            refs[base + ".weight"] = tensors[base + ".weight"].float()

    # Non-mtp backbone placeholder (must be ignored under --prefix mtp.)
    tensors["norm.weight"] = torch.ones(D, dtype=torch.bfloat16)

    per_group_k = (heads // o_groups) * head_dim
    wo_dim = o_groups * o_lora
    mix_hc = (2 + 4) * 4

    for i in range(n_mtp):
        p = f"mtp.{i}."
        _put_fp8(p + "attn.wq_a", (q_lora, D))
        _put_fp8(p + "attn.wkv", (head_dim, D))
        _put_fp8(p + "attn.wq_b", (heads * head_dim, q_lora))
        _put_fp8(p + "attn.wo_a", (wo_dim, per_group_k))
        _put_fp8(p + "attn.wo_b", (D, wo_dim))

        _put_fp8(p + "ffn.shared_experts.w1", (I, D))
        _put_fp8(p + "ffn.shared_experts.w2", (D, I))
        _put_fp8(p + "ffn.shared_experts.w3", (I, D))

        for e in range(E):
            _put_mxfp4(p + f"ffn.experts.{e}.w1", (I, D))
            _put_mxfp4(p + f"ffn.experts.{e}.w3", (I, D))
            _put_mxfp4(p + f"ffn.experts.{e}.w2", (D, I))

        tensors[p + "attn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "ffn_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
        tensors[p + "attn.q_norm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16)
        tensors[p + "attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[p + "attn.attn_sink"] = torch.zeros(heads, dtype=torch.float32)
        tensors[p + "ffn.gate.weight"] = (torch.randn(E, D, generator=g) * 0.05).to(torch.bfloat16)
        tensors[p + "ffn.gate.bias"] = torch.zeros(E, dtype=torch.float32)
        tensors[p + "ffn.gate.bias_vl"] = torch.zeros(E, dtype=torch.float32)
        for kind in ("attn", "ffn"):
            tensors[p + f"hc_{kind}_fn"] = torch.zeros(mix_hc, 4 * D, dtype=torch.float32)
            tensors[p + f"hc_{kind}_base"] = torch.zeros(mix_hc, dtype=torch.float32)
            tensors[p + f"hc_{kind}_scale"] = torch.ones(3, dtype=torch.float32)

    _put_fp8("mtp.0.main_proj", (D, D))
    tensors["mtp.0.main_norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    last = f"mtp.{n_mtp - 1}."
    tensors[last + "norm.weight"] = torch.ones(D, dtype=torch.bfloat16)
    tensors[last + "markov_head.embed.weight"] = (torch.randn(vocab, markov_rank, generator=g) * 0.05).to(torch.bfloat16)
    tensors[last + "markov_head.head.weight"] = (torch.randn(vocab, markov_rank, generator=g) * 0.05).to(torch.bfloat16)
    tensors[last + "confidence_head.proj.weight"] = (torch.randn(1, D + markov_rank, generator=g) * 0.05).to(torch.bfloat16)

    save_file(tensors, str(src_dir / "model.safetensors"))
    return src_dir, refs, cfg_bytes


def test_drafter_moe_mla_t4_and_plain8_tp4_contract(tmp_path: Path):
    """MoE + MLA --prefix mtp. conversion produces TensorFold-compatible gate_up/down, MLA linears,
    exact [1, D+r] confidence head, TP1/TP2/TP4-safe rot_in/rot_out, and clean verify/decode parity."""
    D, I, E, wo_dim = 128, 192, 3, 256
    src_dir, refs, cfg_bytes = _make_dsv41_mtp_source(
        tmp_path / "src_dsv41", n_mtp=2, D=D, I=I, E=E, o_groups=4, o_lora=64, quantized_src=True,
    )
    tgt = _write_target(tmp_path / "model.fitq", cfg_bytes)

    # 1) Packed t4 with --tp-safe 4
    out_t4 = tmp_path / "drafter_t4.fitq"
    rc = fitq_drafter.main([
        "--model", str(src_dir),
        "--prefix", "mtp.",
        "--target", str(tgt),
        "--out", str(out_t4),
        "--linear", "t4",
        "--effort", "keep16",
        "--tp-safe", "4",
        "--device", "cpu",
    ])
    assert rc == 0

    vrec = verify.verify_target(out_t4, require_folder_files=False)
    assert vrec["ok"] is True
    assert vrec["is_drafter"] is True
    assert {1, 2, 4}.issubset(set(vrec["native_tp"]))

    with hx.read(out_t4) as f:
        ts = f.header["tensors"]
        assert f.meta["names"]["layers"] == "mtp."
        assert f.meta["names"]["experts"] == "ffn.experts"
        assert f.meta["drafter"]["tp_safe"] == 4
        assert f.meta["rotation"] == {"rht": True, "had_block_in": None, "had_block_out": None}

        # Non-mtp backbone tensor excluded
        assert "norm.weight" not in ts

        # Auxiliary heads & natives kept exact
        assert ts["mtp.1.confidence_head.proj.weight"]["kind"] == "exact"
        assert ts["mtp.1.confidence_head.proj.weight"]["shape"] == [1, D + 16]
        assert ts["mtp.1.markov_head.embed.weight"]["kind"] == "exact"
        assert ts["mtp.1.markov_head.head.weight"]["kind"] == "exact"
        assert ts["mtp.0.main_proj.weight"]["kind"] == "packed"
        assert ts["mtp.0.main_proj.weight"]["rot_in"] == D

        for i in range(2):
            p = f"mtp.{i}."
            assert ts[p + "ffn.gate.weight"]["kind"] == "exact"
            assert ts[p + "hc_attn_fn"]["kind"] == "exact"
            assert ts[p + "hc_ffn_fn"]["kind"] == "exact"

            # All 5 MLA attention linears + 3 shared_experts quantized (packed, rot_out=1)
            for sfx in (
                "attn.wq_a.weight", "attn.wkv.weight", "attn.wq_b.weight", "attn.wo_a.weight", "attn.wo_b.weight",
                "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight",
            ):
                ent = ts[p + sfx]
                assert ent["kind"] == "packed" and ent["code"] == "t4"
                assert ent["rot_out"] == 1
                assert ent["layer"] == i

            # TP4 column-sharded alignment (wo_b: 256/4=64; shared w2: 192/4=48 -> rot_in=16)
            assert ts[p + "attn.wo_b.weight"]["rot_in"] == 64
            assert (wo_dim // 4) % ts[p + "attn.wo_b.weight"]["rot_in"] == 0
            assert ts[p + "ffn.shared_experts.w2.weight"]["rot_in"] == 16
            assert (I // 4) % ts[p + "ffn.shared_experts.w2.weight"]["rot_in"] == 0
            # Replicated input keeps full rot_in (not over-capped)
            assert ts[p + "attn.wq_a.weight"]["rot_in"] == D

            # Routed experts fused to gate_up (shared sign_in per layer) + down (per-expert sign_in)
            gu_sign = f"DRAFT.in.{p}ffn.experts.gate_up"
            assert gu_sign in ts and ts[gu_sign]["kind"] == "signs" and ts[gu_sign]["n"] == D
            for e in range(E):
                for raw_sfx in ("w1.weight", "w2.weight", "w3.weight"):
                    assert f"{p}ffn.experts.{e}.{raw_sfx}" not in ts
                gu_name = f"{p}ffn.experts.{e}.gate_up"
                dn_name = f"{p}ffn.experts.{e}.down"
                gu_e = ts[gu_name]
                dn_e = ts[dn_name]
                assert gu_e["kind"] == "packed" and gu_e["shape"] == [2 * I, D]
                assert gu_e["sign_in"] == gu_sign and gu_e["rot_in"] == D and gu_e["rot_out"] == 1
                assert dn_e["kind"] == "packed" and dn_e["shape"] == [D, I]
                assert dn_e["sign_in"] == f"DRAFT.in.{dn_name}"
                assert dn_e["rot_in"] == 16 and dn_e["rot_out"] == 1
                assert (I // 4) % dn_e["rot_in"] == 0

            # Numerical decode parity on gate_up (both halves), down, and MLA linear
            w_gu_hat = f.weight(f"{p}ffn.experts.0.gate_up")
            assert _cos_sim(w_gu_hat[:I], refs[f"{p}ffn.experts.0.w1.weight"]) > 0.94
            assert _cos_sim(w_gu_hat[I:], refs[f"{p}ffn.experts.0.w3.weight"]) > 0.94
            w_dn_hat = f.weight(f"{p}ffn.experts.0.down")
            assert _cos_sim(w_dn_hat, refs[f"{p}ffn.experts.0.w2.weight"]) > 0.94
            w_q_hat = f.weight(f"{p}attn.wq_a.weight")
            assert _cos_sim(w_q_hat, refs[f"{p}attn.wq_a.weight"]) > 0.98

    # 2) Default unrotated plain8 with --tp-safe 4: rot_in=1, sign_in=None, zero SignVector records
    out_p8 = tmp_path / "drafter_plain8.fitq"
    rc_p8 = fitq_drafter.main([
        "--model", str(src_dir),
        "--prefix", "mtp.",
        "--target", str(tgt),
        "--out", str(out_p8),
        "--tp-safe", "4",
        "--device", "cpu",
    ])
    assert rc_p8 == 0
    assert verify.verify_target(out_p8, require_folder_files=False)["ok"] is True
    with hx.read(out_p8) as f:
        ts = f.header["tensors"]
        assert not any(e["kind"] == "signs" for e in ts.values())
        assert ts["mtp.0.ffn.experts.0.gate_up"]["kind"] == "plain8"
        assert ts["mtp.0.ffn.experts.0.gate_up"]["rot_in"] == 1
        assert ts["mtp.0.ffn.experts.0.gate_up"]["sign_in"] is None
        assert ts["mtp.0.ffn.experts.0.down"]["rot_in"] == 1
        assert ts["mtp.0.ffn.experts.0.down"]["sign_in"] is None
        assert ts["mtp.1.confidence_head.proj.weight"]["kind"] == "exact"


def test_drafter_dense_t4_and_numeric_prefix_preserved(tmp_path: Path):
    """Dense drafters (including numeric --prefix mtp.) keep existing meta.names and t4 behavior unchanged."""
    cfg_bytes = json.dumps({"model_type": "qwen3", "num_hidden_layers": 1}).encode("utf-8")
    tgt = _write_target(tmp_path / "dense_target.fitq", cfg_bytes, model_type="qwen3")

    dsrc = tmp_path / "dense_src"
    dsrc.mkdir()
    (dsrc / "config.json").write_bytes(cfg_bytes)
    g = torch.Generator().manual_seed(5)
    save_file(
        {
            "mtp.0.fc.weight": (torch.randn(32, 32, generator=g) * 0.05).to(torch.bfloat16),
            "mtp.0.norm.weight": torch.ones(32, dtype=torch.bfloat16),
        },
        str(dsrc / "model.safetensors"),
    )

    out = tmp_path / "dense_t4.fitq"
    rc = fitq_drafter.main([
        "--model", str(dsrc),
        "--prefix", "mtp.",
        "--target", str(tgt),
        "--out", str(out),
        "--linear", "t4",
        "--effort", "keep16",
        "--device", "cpu",
    ])
    assert rc == 0
    assert verify.verify_target(out, require_folder_files=False)["ok"] is True
    with hx.read(out) as f:
        assert f.meta["names"]["layers"] == "mtp.layers."
        assert f.meta["names"]["experts"] == "mlp.experts"
        assert "tp_safe" not in f.meta["drafter"]
        ent = f.header["tensors"]["mtp.0.fc.weight"]
        assert ent["kind"] == "packed" and ent["code"] == "t4" and ent["layer"] == -1 and ent["rot_in"] == 32


def test_drafter_moe_planted_faults_and_tp4_width_control(tmp_path: Path):
    """Planted-fault controls: incomplete triplet, non-contiguous indices, shape mismatch,
    invalid --tp-safe 0, and --tp-safe 1 vs 4 on K=2304 (TP4 slice 576)."""
    cfg_bytes = json.dumps({"model_type": "deepseek_v41", "num_hidden_layers": 1}).encode("utf-8")
    tgt = _write_target(tmp_path / "target.fitq", cfg_bytes)

    def _run_case(name: str, weights: dict[str, torch.Tensor], extra: list[str] | None = None) -> tuple[int, Path]:
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_bytes(cfg_bytes)
        save_file(weights, str(d / "model.safetensors"))
        out = tmp_path / f"{name}.fitq"
        argv = [
            "--model", str(d), "--prefix", "mtp.", "--target", str(tgt), "--out", str(out),
            "--linear", "plain8", "--device", "cpu", *(extra or []),
        ]
        return fitq_drafter.main(argv), out

    # 1) Missing w3 (incomplete expert triplet) -> fail loudly (exit 2)
    rc_missing, out_missing = _run_case("fault_missing_w3", {
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w2.weight": torch.randn(32, 32, dtype=torch.bfloat16),
    })
    assert rc_missing == 2 and not out_missing.exists()

    # 2) Non-contiguous indices (0 and 2, missing 1) -> fail loudly (exit 2)
    rc_gap, out_gap = _run_case("fault_gap", {
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w3.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w2.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.2.w1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.2.w3.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.2.w2.weight": torch.randn(32, 32, dtype=torch.bfloat16),
    })
    assert rc_gap == 2 and not out_gap.exists()

    # 3) Shape mismatch (w1 [32, 32] vs w3 [48, 32]) -> fail loudly (exit 2)
    rc_shape, out_shape = _run_case("fault_shape", {
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w3.weight": torch.randn(48, 32, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w2.weight": torch.randn(32, 32, dtype=torch.bfloat16),
    })
    assert rc_shape == 2 and not out_shape.exists()

    # 4) Invalid --tp-safe 0 -> fail loudly (exit 2)
    rc_tp0, out_tp0 = _run_case("fault_tp0", {
        "mtp.0.attn.wq_a.weight": torch.randn(32, 32, dtype=torch.bfloat16),
    }, extra=["--tp-safe", "0"])
    assert rc_tp0 == 2 and not out_tp0.exists()

    # 5) Real DeepSeek-V4.1 K=2304 TP4 control (2304 // 4 = 576 = 9 * 64):
    #    --tp-safe 1 picks rot_in=256 (FAILS 576 % 256 != 0), --tp-safe 4 picks rot_in=64 (PASSES 576 % 64 == 0).
    k2304_weights = {
        "mtp.0.ffn.experts.0.w1.weight": torch.randn(2304, 64, dtype=torch.bfloat16) * 0.05,
        "mtp.0.ffn.experts.0.w3.weight": torch.randn(2304, 64, dtype=torch.bfloat16) * 0.05,
        "mtp.0.ffn.experts.0.w2.weight": torch.randn(64, 2304, dtype=torch.bfloat16) * 0.05,
    }
    rc_tp1, out_tp1 = _run_case("ctrl_k2304_tp1", k2304_weights, extra=["--rot-in-max", "1024", "--tp-safe", "1"])
    assert rc_tp1 == 0
    with hx.read(out_tp1) as f:
        r_bad = f.header["tensors"]["mtp.0.ffn.experts.0.down"]["rot_in"]
        assert r_bad == 256 and (2304 // 4) % r_bad != 0

    rc_tp4, out_tp4 = _run_case("ctrl_k2304_tp4", k2304_weights, extra=["--rot-in-max", "1024", "--tp-safe", "4"])
    assert rc_tp4 == 0
    v4 = verify.verify_target(out_tp4, require_folder_files=False)
    assert v4["ok"] is True and {1, 2, 4}.issubset(set(v4["native_tp"]))
    with hx.read(out_tp4) as f:
        r_ok = f.header["tensors"]["mtp.0.ffn.experts.0.down"]["rot_in"]
        assert r_ok == 64 and (2304 // 4) % r_ok == 0
        assert f.header["tensors"]["mtp.0.ffn.experts.0.gate_up"]["rot_in"] == 64
