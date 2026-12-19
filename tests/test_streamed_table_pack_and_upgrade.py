# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for disk-backed FilePart streaming, sharded pwrite table encoding, and --allow-converter-upgrade."""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize as fq
from fitq.convert import assembly, driver
from fitq.convert.driver_workers import ChunkStore
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    WEIGHTS_NAME,
    DirectWriter,
    FilePart,
    HxFormatError,
    NAMES_01,
    Names,
    PrepackedRecord,
    TableRowsTensor,
    WritePool,
    Writer,
    _encode_table,
    _parts_sha256,
    load_source,
    plan_sidecar_path,
    read as fitq_read,
    write_plan_sidecar,
)
from fitq.format.tables import (
    encode_table_range_to_pwrite,
    encode_table_streamed,
    table_wire_spec,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_meta(names: Names) -> dict:
    return {
        "partial": None,
        "snapshot": "1.0",
        "names": names.as_dict(),
        "source_files": {},
    }


class _DummyClock:
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def phase(self, _name: str):
        return self._Ctx()


class _MemCheckpoint:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._t = tensors
        self.blocks: dict = {}
        self.map = {k: "model.safetensors" for k in tensors}

    def shape(self, k: str) -> tuple[int, ...]:
        return tuple(self._t[k].shape)

    def dtype(self, k: str) -> str:
        return "BF16" if self._t[k].dtype == torch.bfloat16 else "F32"

    def memmap(self, k: str) -> np.ndarray:
        t = self._t[k]
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy()
        return t.numpy()

    def get(self, k: str) -> torch.Tensor:
        return self._t[k]


class _FakeSettings:
    def record_names(self) -> dict:
        return NAMES_01.as_dict()


def _make_tiny_cpu_model(root: Path, *, vocab: int = 32, hidden: int = 32, n_layers: int = 1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": hidden,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    g = torch.Generator().manual_seed(7)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, generator=g, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, generator=g, dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            tensors[f"{p}.{proj}.weight"] = torch.randn(hidden, hidden, generator=g, dtype=torch.bfloat16) * 0.05
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_file_part_streaming_and_writepool_bit_exact_parity(tmp_path: Path):
    """Multi-shard pwrite + relative FilePart produces 100% byte-identical .fitq across DirectWriter, Writer, and WritePool."""
    names = NAMES_01
    R, d = 640, 64
    g = torch.Generator().manual_seed(123)
    E = torch.randn(R, d, generator=g, dtype=torch.float32)
    E[7].zero_()  # exercise SCALE_FLOOR path
    name = "model.layers.1.engram.embed.weight"

    def _read_rows(r0: int, r1: int) -> torch.Tensor:
        return E[r0:r1].clone()

    # Reference in-memory TableRowsTensor -> DirectWriter + Writer
    ref_rec = encode_table_streamed(name, (R, d), _read_rows, "int8row", role="table", device="cpu", chunk_rows=128)
    ref_dw = tmp_path / "ref_dw.fitq"
    dw = DirectWriter(ref_dw, names)
    dw.plan(ref_rec)
    dw.begin(_base_meta(names))
    dw.put(ref_rec)
    dw.finish()

    ref_sp = tmp_path / "ref_sp.fitq"
    sp = Writer(ref_sp, tmp_path / "spool_ref", names)
    sp.add(ref_rec)
    sp.close(_base_meta(names))
    assert _sha256(ref_dw) == _sha256(ref_sp)

    # New streamed pwrite path across 3 disjoint shards -> FilePart PrepackedRecord
    tdir = tmp_path / "TABLE.parts"
    tdir.mkdir()
    entry, data_key, scale_b, data_b = table_wire_spec(name, (R, d), "int8row", names, role="table")
    scale_p = tdir / "engram.scale.bin"
    data_p = tdir / f"engram.{data_key}.bin"
    with open(scale_p, "wb") as f:
        f.truncate(scale_b)
    with open(data_p, "wb") as f:
        f.truncate(data_b)

    for r0, r1 in ((0, 200), (200, 450), (450, R)):
        encode_table_range_to_pwrite(
            name, (R, d), r0, r1, _read_rows, "int8row", scale_p, data_p, names,
            role="table", device="cpu", chunk_rows=128,
        )

    sha = _parts_sha256({"scale": FilePart(str(scale_p), scale_b), data_key: FilePart(str(data_p), data_b)})
    rec = PrepackedRecord(
        name=name,
        entry=entry,
        parts={"scale": FilePart(scale_p.name, scale_b), data_key: FilePart(data_p.name, data_b)},
        sha256=sha,
        record_name=name,
        names_meta=names.meta(),
    )
    pt_p = tdir / "engram.pt"
    torch.save(rec, pt_p)
    loaded = load_source(pt_p)
    write_plan_sidecar(pt_p, loaded, names)

    # DirectWriter with FilePart
    out_dw = tmp_path / "fp_dw.fitq"
    dw2 = DirectWriter(out_dw, names, verify_prepacked=True)
    dw2.plan(loaded[0])
    dw2.begin(_base_meta(names))
    dw2.put(loaded[0])
    dw2.finish()

    # Writer (spool) with FilePart (_part_u8 memmap path)
    out_sp = tmp_path / "fp_sp.fitq"
    sp2 = Writer(out_sp, tmp_path / "spool_fp", names)
    sp2.add(loaded[0])
    sp2.close(_base_meta(names))

    # WritePool(procs=1) with plan sidecar + _put_source streaming
    out_wp = tmp_path / "fp_wp.fitq"
    dw3 = DirectWriter(out_wp, names, verify_prepacked=True)
    with WritePool(dw3, [pt_p], procs=1, threads=1) as pool:
        pool.plan(lambda _fn: iter(()))
        dw3.begin(_base_meta(names))
        pool.put(lambda _fn: iter(()))
    dw3.finish()

    want_sha = _sha256(ref_dw)
    assert _sha256(out_dw) == want_sha
    assert _sha256(out_sp) == want_sha
    assert _sha256(out_wp) == want_sha

    with fitq_read(ref_dw) as f_ref, fitq_read(out_wp) as f_new:
        assert torch.equal(f_ref.weight(name), f_new.weight(name))


@pytest.mark.parametrize("d", [256, 320])
def test_packedrow_chunked_pwrite_matches_encode_table_bytes(tmp_path: Path, monkeypatch, d: int):
    """Chunked pwrite for packedrow (both full pieces and tail ring) matches whole-table _encode_table bit-for-bit."""
    from fitq.format import tables as tbl_mod

    names = NAMES_01
    choice = CodeChoice("t4", "1x")
    R = 300
    g = torch.Generator().manual_seed(42 + d)
    E = torch.randn(R, d, generator=g, dtype=torch.float32)
    full_scales = torch.linspace(0.25, 2.0, R, dtype=torch.float16)
    n_steps = d // choice.V
    mask = (1 << choice.L) - 1
    full_states = torch.randint(0, mask + 1, (R, n_steps), generator=g, dtype=torch.int64)
    # Force valid cyclic states by feeding deterministic states built from the chunk row values
    row_id_col = torch.arange(R, dtype=torch.float32)
    E_tagged = E.clone()
    E_tagged[:, 0] = row_id_col

    # Build valid cyclic tail-biting states per row using symbols -> states so _encode_table accepts them
    from fitq.format.header import states_from_symbols
    from fitq.format.tables import pieces as tbl_pieces

    def _rand_states(b: int, n_st: int) -> torch.Tensor:
        if choice.pm.is_split:
            csym = torch.randint(0, 1 << choice.pm.kS_c, (b, n_st), generator=g, dtype=torch.int64)
            coarse = states_from_symbols(csym, choice.pm.kS_c, choice.L)
            f_lanes = torch.randint(0, 1 << choice.pm.f_bits, (b, n_st, 4), generator=g, dtype=torch.int64)
            fp = f_lanes[..., 0] | (f_lanes[..., 1] << 4) | (f_lanes[..., 2] << 8) | (f_lanes[..., 3] << 12)
            return coarse | (fp << 32)
        sym = torch.randint(0, 1 << choice.kS, (b, n_st), generator=g, dtype=torch.int64)
        return states_from_symbols(sym, choice.kS, choice.L)

    nf, r = tbl_pieces(d)
    st_parts = [_rand_states(R * nf, 256 // choice.V).reshape(R, -1)]
    if r:
        st_parts.append(_rand_states(R, r // choice.V))
    full_states = torch.cat(st_parts, dim=1)

    def _fake_packed_rows(name, chunk, role="embedding", device="cuda", choice=None, need_recon=True, **_kw):
        idx = chunk[:, 0].long()
        return TableRowsTensor(
            name, "packedrow", tuple(chunk.shape),
            full_scales[idx].clone(), full_states[idx].clone(),
            code=choice.describe(), role=role,
        ), None

    monkeypatch.setattr(tbl_mod, "packed_rows", _fake_packed_rows)

    name = "model.layers.1.engram.embed.weight"
    whole_rec = TableRowsTensor(name, "packedrow", (R, d), full_scales, full_states, code=choice.describe(), role="table")
    _, want_entry, want_parts = _encode_table(whole_rec, names)

    entry, data_key, scale_b, data_b = table_wire_spec(name, (R, d), choice, names, role="table")
    assert entry == want_entry
    assert data_key == "streams"
    assert scale_b == want_parts["scale"].nbytes
    assert data_b == want_parts["streams"].nbytes

    scale_p, data_p = tmp_path / "p.scale.bin", tmp_path / "p.streams.bin"
    for p, nb in ((scale_p, scale_b), (data_p, data_b)):
        with open(p, "wb") as f:
            f.truncate(nb)

    def _read_rows(r0: int, r1: int) -> torch.Tensor:
        return E_tagged[r0:r1].clone()

    for r0, r1 in ((0, 111), (111, 237), (237, R)):
        encode_table_range_to_pwrite(
            name, (R, d), r0, r1, _read_rows, choice, scale_p, data_p, names,
            role="table", device="cpu", chunk_rows=64,
        )

    assert scale_p.read_bytes() == bytes(memoryview(want_parts["scale"]))
    assert data_p.read_bytes() == bytes(memoryview(want_parts["streams"]))


def test_file_part_moved_work_dir_relative_resolution(tmp_path: Path):
    """Moving --work to another directory keeps relative FilePart records readable and writable."""
    names = NAMES_01
    R, d = 160, 32
    E = torch.randn(R, d, generator=torch.Generator().manual_seed(9))
    name = "model.layers.1.engram.embed.weight"
    entry, data_key, scale_b, data_b = table_wire_spec(name, (R, d), "int8row", names, role="table")

    work_a = tmp_path / "work_a" / "layers" / "TABLE.parts"
    work_a.mkdir(parents=True)
    scale_p, data_p = work_a / "tbl.scale.bin", work_a / f"tbl.{data_key}.bin"
    for p, nb in ((scale_p, scale_b), (data_p, data_b)):
        with open(p, "wb") as f:
            f.truncate(nb)
    encode_table_range_to_pwrite(
        name, (R, d), 0, R, lambda r0, r1: E[r0:r1].clone(), "int8row", scale_p, data_p, names, device="cpu"
    )
    sha = _parts_sha256({"scale": FilePart(str(scale_p), scale_b), data_key: FilePart(str(data_p), data_b)})
    rec = PrepackedRecord(
        name=name, entry=entry,
        parts={"scale": FilePart(scale_p.name, scale_b), data_key: FilePart(data_p.name, data_b)},
        sha256=sha, record_name=name, names_meta=names.meta(),
    )
    torch.save(rec, work_a / "tbl.pt")
    write_plan_sidecar(work_a / "tbl.pt", load_source(work_a / "tbl.pt"), names)

    work_b = tmp_path / "work_b"
    shutil.move(str(tmp_path / "work_a"), str(work_b))
    moved_pt = work_b / "layers" / "TABLE.parts" / "tbl.pt"
    out_fitq = tmp_path / "moved.fitq"
    dw = DirectWriter(out_fitq, names, verify_prepacked=True)
    with WritePool(dw, [moved_pt], procs=1, threads=1) as pool:
        pool.plan(lambda _fn: iter(()))
        dw.begin(_base_meta(names))
        pool.put(lambda _fn: iter(()))
    dw.finish()
    assert out_fitq.is_file()


def test_file_part_validation_errors_and_low_disk_sidecar_cleanup(tmp_path: Path):
    """Missing/truncated FilePart raises HxFormatError; WritePool delete_sources removes .pt, .plan.json, and .bin sidecars."""
    names = NAMES_01
    R, d = 128, 32
    E = torch.randn(R, d, generator=torch.Generator().manual_seed(11))
    name = "model.layers.1.engram.embed.weight"
    entry, data_key, scale_b, data_b = table_wire_spec(name, (R, d), "int8row", names, role="table")

    tdir = tmp_path / "TABLE.parts"
    tdir.mkdir()
    scale_p, data_p = tdir / "tbl.scale.bin", tdir / f"tbl.{data_key}.bin"
    for p, nb in ((scale_p, scale_b), (data_p, data_b)):
        with open(p, "wb") as f:
            f.truncate(nb)
    encode_table_range_to_pwrite(
        name, (R, d), 0, R, lambda r0, r1: E[r0:r1].clone(), "int8row", scale_p, data_p, names, device="cpu"
    )
    sha = _parts_sha256({"scale": FilePart(str(scale_p), scale_b), data_key: FilePart(str(data_p), data_b)})
    rec = PrepackedRecord(
        name=name, entry=entry,
        parts={"scale": FilePart(scale_p.name, scale_b), data_key: FilePart(data_p.name, data_b)},
        sha256=sha, record_name=name, names_meta=names.meta(),
    )
    pt_p = tdir / "tbl.pt"
    torch.save(rec, pt_p)
    write_plan_sidecar(pt_p, load_source(pt_p), names)

    # Truncated FilePart -> HxFormatError
    orig_data = data_p.read_bytes()
    data_p.write_bytes(orig_data[:-4])
    with pytest.raises(HxFormatError, match="expected"):
        dw_bad = DirectWriter(tmp_path / "bad.fitq", names)
        dw_bad.plan(load_source(pt_p)[0])

    # Missing FilePart -> HxFormatError
    data_p.unlink()
    with pytest.raises(HxFormatError, match="does not exist"):
        dw_miss = DirectWriter(tmp_path / "miss.fitq", names)
        dw_miss.plan(load_source(pt_p)[0])

    # Restore and confirm delete_sources cleans .pt, .plan.json, .scale.bin, .u8.bin
    data_p.write_bytes(orig_data)
    out_ok = tmp_path / "ok.fitq"
    dw_ok = DirectWriter(out_ok, names, verify_prepacked=True)
    with WritePool(dw_ok, [pt_p], procs=1, threads=1) as pool:
        pool.plan(lambda _fn: iter(()))
        dw_ok.begin(_base_meta(names))
        pool.put(lambda _fn: iter(()), delete_sources={pt_p})
    dw_ok.finish()
    assert not pt_p.exists()
    assert not plan_sidecar_path(pt_p).exists()
    assert not scale_p.exists()
    assert not data_p.exists()


def test_encode_tables_sharded_worker_cooperation_and_crash_resume(tmp_path: Path, monkeypatch):
    """Sharded encode_tables cooperates with work_table_shards, cleans scratch, and repairs missing sidecar on resume."""
    monkeypatch.setattr(assembly, "TABLE_SHARD_ROWS", 128)
    work = tmp_path / "work"
    (work / "layers").mkdir(parents=True)
    name = "model.layers.1.engram.embed.weight"
    E = torch.randn(320, 32, generator=torch.Generator().manual_seed(55), dtype=torch.bfloat16)
    arch = SimpleNamespace(ck=_MemCheckpoint({name: E}))
    st = _FakeSettings()
    a = SimpleNamespace(table="int8row", table_choice="int8row", expert_workers=True)
    logs: list[str] = []

    def _mk_store(s_name: str):
        return ChunkStore(s_name, work=work, log=logs.append)

    # Pre-run a worker thread that races with lead to claim shards once manifest appears
    worker_did = {"ran": False}
    stop_ev = threading.Event()

    def _worker():
        tparts = work / "layers" / "TABLE.parts"
        while not stop_ev.is_set():
            if assembly.work_table_shards(arch, st, a, "cpu", tparts, logs.append, who="worker"):
                worker_did["ran"] = True
            stop_ev.wait(0.02)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    try:
        unique_leaf = assembly.encode_tables(arch, st, [name], a, "cpu", _DummyClock(), _mk_store, logs.append)
    finally:
        stop_ev.set()
        th.join(timeout=5.0)

    key = assembly.table_key(name, unique_leaf)
    tparts = work / "layers" / "TABLE.parts"
    pt_p = tparts / f"{key}.pt"
    assert pt_p.is_file()
    assert plan_sidecar_path(pt_p).is_file()
    assert (tparts / f"{key}.scale.bin").is_file()
    assert (tparts / f"{key}.u8.bin").is_file()
    assert not (tparts / f"{key}.shards").exists()
    assert not list(tparts.glob(f"{key}.s*.claim"))

    # Simulate crash right after tstore.save() (missing .plan.json + leftover .shards/ & .claim)
    plan_sidecar_path(pt_p).unlink()
    (tparts / f"{key}.shards").mkdir()
    (tparts / f"{key}.shards" / "s00000.done").write_bytes(b"")
    (tparts / f"{key}.s00000.claim").write_text('{"host":"old","pid":1}', encoding="utf-8")

    assembly.encode_tables(arch, st, [name], a, "cpu", _DummyClock(), _mk_store, logs.append)
    assert plan_sidecar_path(pt_p).is_file()
    assert not (tparts / f"{key}.shards").exists()
    assert not list(tparts.glob(f"{key}.s*.claim"))


def test_allow_converter_upgrade_gating_and_plan_signature(tmp_path: Path):
    """--allow-converter-upgrade resumes iff ONLY package hashes differ; plan_signature stays invariant."""
    model_dir = _make_tiny_cpu_model(tmp_path / "model")
    tokens_p = tmp_path / "tokens.pt"
    torch.save(torch.randint(0, 32, (2, 16), generator=torch.Generator().manual_seed(3), dtype=torch.int64), tokens_p)
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"

    base_argv = [
        "--model", str(model_dir),
        "--text-legacy", str(tokens_p),
        "--bits", "4",
        "--rounding", "onesided",
        "--attn", "plain8",
        "--role-code", "mlp=plain8",
        "--head", "exact",
        "--calib-bs", "2",
        "--write-procs", "1",
        "--quality-rows", "0",
        "--device", "cpu",
        "--keep-work",
        "--out", str(out_dir),
        "--work", str(work_dir),
    ]
    driver.main(base_argv)
    state_p = work_dir / "state.json"
    orig_state = json.loads(state_p.read_text(encoding="utf-8"))
    orig_sig = orig_state["sig"]

    # 1. Mutate ONLY package hashes + sig (simulating a converter code upgrade)
    upgraded_state = json.loads(json.dumps(orig_state))
    upgraded_state["sig"] = "0" * 64
    pkg = dict(upgraded_state["inputs"]["package"])
    first_k = next(iter(pkg))
    pkg[first_k] = "f" * 64
    upgraded_state["inputs"]["package"] = pkg
    state_p.write_text(json.dumps(upgraded_state), encoding="utf-8")

    # Without --allow-converter-upgrade -> refused
    with pytest.raises(SystemExit, match="package"):
        driver.main(base_argv)

    # With --allow-converter-upgrade -> accepted, preserves original sig & inputs, records upgrade
    driver.main([*base_argv, "--allow-converter-upgrade"])
    resumed_state = json.loads(state_p.read_text(encoding="utf-8"))
    assert resumed_state["sig"] == "0" * 64
    assert resumed_state["inputs"]["package"][first_k] == "f" * 64
    assert len(resumed_state.get("converter_upgrades", [])) == 1
    assert resumed_state["converter_upgrades"][0]["from"][first_k] == "f" * 64

    # 2. Mutate a non-package key (recipe) -> refused EVEN WITH --allow-converter-upgrade
    bad_state = json.loads(json.dumps(upgraded_state))
    bad_state["inputs"]["recipe"] = {**bad_state["inputs"]["recipe"], "damp": 999.0}
    state_p.write_text(json.dumps(bad_state), encoding="utf-8")
    with pytest.raises(SystemExit, match="recipe"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 3. quantize.plan_signature invariance and forwarding to convert argv
    text_dir = tmp_path / "calib"
    text_dir.mkdir()
    torch.save(torch.randint(0, 32, (4, 16), dtype=torch.int64), text_dir / "tokens.pt")
    (text_dir / "manifest.json").write_text(json.dumps({"rows": 4, "seq_len": 16, "base_rows": 4}), encoding="utf-8")

    q_base = [
        "--model", str(model_dir),
        "--text", str(text_dir),
        "--bits", "4",
        "--quality", "fast",
        "--device", "cpu",
        "--out", str(tmp_path / "qout"),
        "--work", str(tmp_path / "qwork"),
    ]
    p1 = fq.build_plan(fq.parser().parse_args(q_base))
    p2 = fq.build_plan(fq.parser().parse_args([*q_base, "--allow-converter-upgrade"]))
    assert fq.plan_signature(p1) == fq.plan_signature(p2)
    conv2 = next(s for s in p2["stages"] if s["name"] == "convert")
    assert "--allow-converter-upgrade" in conv2["argv"]
    assert orig_sig != "0" * 64
