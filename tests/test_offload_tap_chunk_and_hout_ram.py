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


def test_build_hout_waves_plan_honors_max_host_ram_when_offloading(tmp_path: Path):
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

    # DeepSeek-V4.1 (25.3 GiB layer, max_gram_dim=32768) on 61.86 GiB free VRAM:
    # hout backward headroom (10 + 4.4 + 24 = 38.4 GiB) triggers CPU expert offload -> capped to 2 GPUs under 96 GiB.
    plan_dsv41_64g = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="auto",
        max_gram_dim=32768,
        free_vram_bytes_override=int(61.86 * (1 << 30)),
    )
    assert plan_dsv41_64g is not None
    assert len(plan_dsv41_64g["waves"][0]) == 2

    # Same DeepSeek-V4.1 on 80 GiB GPU (78 GiB free): fits on GPU even in hout backward -> all 4 GPUs.
    plan_dsv41_80g = _build_hout_waves_plan(
        **common,
        max_layer_params=int(13.6e9),
        offload_mode="auto",
        max_gram_dim=32768,
        free_vram_bytes_override=int(78.0 * (1 << 30)),
    )
    assert plan_dsv41_80g is not None
    assert len(plan_dsv41_80g["waves"][0]) == 4

    # Direct check of hout_offload_vram_headroom_bytes on _FakeArch (64 GiB vs 80 GiB).
    hdr_dsv41 = hout_offload_vram_headroom_bytes(hout_acc_bytes=int(6.94 * (1 << 30)), max_gram_dim=32768)
    raw = _dsv41_layer_raw()
    arch_64g = _FakeArch(int(61.86 * (1 << 30)), tap_chunk=0)
    arch_64g.offload_vram_headroom_bytes = hdr_dsv41
    off_64, chk_64 = arch_64g._plan_layer_offload(raw, "layer 39")
    assert len(off_64) == 2 and chk_64 is not None and chk_64 > 0
    arch_80g = _FakeArch(int(78.0 * (1 << 30)), tap_chunk=0)
    arch_80g.offload_vram_headroom_bytes = hdr_dsv41
    off_80, chk_80 = arch_80g._plan_layer_offload(raw, "layer 39")
    assert off_80 == set() and chk_80 is None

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
