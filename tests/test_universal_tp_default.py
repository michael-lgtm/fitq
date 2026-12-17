# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for universal multi-node TP default (sharded rot_in <= 128, replicated rot_in uncapped)."""
from __future__ import annotations

import pytest
import torch

from fitq.budget.probe_math import _rotated_standin_2d, _rotated_standin_3d
from fitq.convert.cli_args import DEFAULTS, FIXED, parser as conv_parser, recipe_of
from fitq.format.codes import CodeChoice, default_code
from fitq.format.hadamard import (
    DEFAULT_SHARDED_ROT_IN_MAX,
    Rotations,
    native_tp_compatibility,
    sharded_rot_in_cap,
    tp_safe_block,
    validate_rot_in_sharded_max,
)
from fitq.plan import parse_targeting_options, parser as plan_parser


def test_validate_rot_in_sharded_max_valid_and_refuses_invalid():
    assert validate_rot_in_sharded_max(None) is None
    assert validate_rot_in_sharded_max(0) is None
    assert validate_rot_in_sharded_max(16) == 16
    assert validate_rot_in_sharded_max(64) == 64
    assert validate_rot_in_sharded_max(128) == 128
    assert validate_rot_in_sharded_max(256) == 256
    for bad in (-1, 1, 8, 24, 96, 100, True, "128"):
        with pytest.raises(ValueError):
            validate_rot_in_sharded_max(bad)


def test_rotations_universal_tp_default_caps_only_col_sharded_inputs():
    rots = Rotations(
        seed=0, device="cpu", max_block_in=None, max_block_out=128,
        tp_div=1, max_block_in_sharded=DEFAULT_SHARDED_ROT_IN_MAX,
    )
    # Replicated inputs stay wide (2048 / 4096) — never cut by TP
    assert rots.get("L0.in.self_attn.q_proj", 2048).b == 2048
    assert rots.get("L0.in.linear_attn.in_proj_qkv", 2048).b == 2048
    assert rots.get("L0.in.mlp.gate_proj", 2048).b == 2048
    assert rots.get("L0.in.mlp.experts.0.gate_up", 2048).b == 2048
    # Row-parallel (col-sharded) inputs are capped <= 128 out of the box
    assert rots.get("L0.in.self_attn.o_proj", 4096).b == 128
    assert rots.get("L0.in.linear_attn.out_proj", 4096).b == 128
    assert rots.get("L0.in.mlp.down_proj", 512).b == 128
    assert rots.get("L0.in.mlp.experts.0.down", 512).b == 128
    # Odd 384-wide Spark slice compatibility (384 = 3 * 128 -> pow2_block(384, 128) == 128)
    assert rots.get("L0.in.self_attn.o_proj_spark", 384).b == 128
    # Outputs stay <= 128
    assert rots.get("L0.out.self_attn.q_proj", 4096).b == 128

    # Single-node opt-in (max_block_in_sharded=None) restores full wide blocks
    rots_sn = Rotations(seed=0, device="cpu", max_block_in=None, max_block_out=128, tp_div=1, max_block_in_sharded=None)
    assert rots_sn.get("L0.in.self_attn.o_proj", 4096).b == 4096
    assert rots_sn.get("L0.in.mlp.experts.0.down", 512).b == 512

    # Additional --tp-safe 8 still stacks cleanly on 512-wide down_proj -> 64
    rots_tp8 = Rotations(seed=0, device="cpu", max_block_in=None, max_block_out=128, tp_div=8, max_block_in_sharded=128)
    assert rots_tp8.get("L0.in.mlp.experts.0.down", 512).b == 64
    assert rots_tp8.get("L0.in.self_attn.o_proj", 4096).b == 128
    assert rots_tp8.get("L0.in.mlp.experts.0.gate_up", 2048).b == 2048


def test_native_tp_compatibility_under_universal_default():
    # Qwen4-like dims (o_proj=4096, down=512; row_sharded=512, 4096) with default sharded cap 128
    cap = sharded_rot_in_cap(None, DEFAULT_SHARDED_ROT_IN_MAX)
    assert cap == 128
    col_pairs = [(k, tp_safe_block(k, 1, cap)) for k in (4096, 512)]
    row_pairs = [(n, tp_safe_block(n, 1, 128)) for n in (4096, 512)]
    nt = native_tp_compatibility(col_pairs, row_sharded=row_pairs)
    assert nt == [1, 2, 4]
    # Standard K>=1024 model supports TP=1, 2, 4, 8 out of the box
    nt_wide = native_tp_compatibility([(4096, 128), (1024, 128)], row_sharded=[(4096, 128), (1024, 128)])
    assert 8 in nt_wide and 4 in nt_wide and 2 in nt_wide


def test_cli_and_plan_default_and_single_node_opt_in():
    assert DEFAULTS["rot_in_sharded_max"] == 128
    # Removed legacy --rot-in-sharded-max flag must stay refused; invalid --tp-safe 0 must be refused
    for p_fn, base in (
        (plan_parser, ["--model", "/tmp/m", "--bpw", "3.5"]),
        (conv_parser, ["--model", "/tmp/m", "--text", "/tmp/t", "--out", "/tmp/o", "--bits", "4"]),
    ):
        with pytest.raises(SystemExit):
            p_fn().parse_args([*base, "--tp-safe", "0"])
        with pytest.raises(SystemExit):
            p_fn().parse_args([*base, "--rot-in-sharded-max", "64"])
        parsed_tp4 = p_fn().parse_args([*base, "--tp-safe", "4"])
        assert parsed_tp4.tp_safe == 4

    # Plan default -> universal TP (rot_in_sharded_max=128)
    pa_def = plan_parser().parse_args(["--model", "/tmp/m", "--bpw", "3.5"])
    opts_def = parse_targeting_options(pa_def)
    assert opts_def["rot_in_sharded_max"] == 128
    assert opts_def["single_node"] is False

    # Plan --single-node -> uncapped single-node opt-in
    pa_sn = plan_parser().parse_args(["--model", "/tmp/m", "--bpw", "3.5", "--single-node"])
    opts_sn = parse_targeting_options(pa_sn)
    assert opts_sn["rot_in_sharded_max"] is None
    assert opts_sn["single_node"] is True
    assert opts_sn["tp_safe"] == 1

    # Driver recipe records rot_in_sharded_max (128 default vs None on --single-node)
    c4 = CodeChoice(default_code(4), None, None, "auto")
    a_def = conv_parser().parse_args(["--model", "/tmp/m", "--text", "/tmp/t", "--out", "/tmp/o", "--bits", "4"])
    for fk in FIXED:
        setattr(a_def, fk, DEFAULTS[fk])
    r_def = recipe_of(a_def, c4)
    assert r_def["rot_in_sharded_max"] == 128

    a_sn = conv_parser().parse_args(["--model", "/tmp/m", "--text", "/tmp/t", "--out", "/tmp/o", "--bits", "4", "--single-node"])
    for fk in FIXED:
        setattr(a_sn, fk, DEFAULTS[fk])
    r_sn = recipe_of(a_sn, c4)
    assert r_sn["rot_in_sharded_max"] is None
    assert r_sn["deviations"].get("single_node") is True


def test_probe_math_respects_rot_in_max_on_2d_and_3d():
    torch.manual_seed(0)
    W2 = torch.randn(32, 512, dtype=torch.float32)
    W2[:, 0] *= 12.0  # outlier channel so 512 vs 128 rotation differs measurably
    q_full, e_full, _ = _rotated_standin_2d(W2, bits=4, seed=7, rot_out=True, rot_in_max=None)
    q_128, e_128, _ = _rotated_standin_2d(W2, bits=4, seed=7, rot_out=True, rot_in_max=128)
    assert not torch.equal(q_full, q_128)
    assert e_128 != e_full

    W3 = torch.randn(4, 32, 512, dtype=torch.float32)
    W3[:, :, 0] *= 12.0
    q3_full, e3_full, _, _ = _rotated_standin_3d(W3, bits=4, seed=7, rot_out=True, rot_in_max=None)
    q3_128, e3_128, _, _ = _rotated_standin_3d(W3, bits=4, seed=7, rot_out=True, rot_in_max=128)
    assert not torch.equal(q3_full, q3_128)
    assert e3_128 != e3_full
