# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Tests for disk-backed FilePart streaming, sharded pwrite table encoding, and --allow-converter-upgrade."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fitq import quantize as fq
from fitq.convert import assembly, driver
from fitq.convert.driver_workers import ChunkStore
from fitq.format import writer as writer_mod
from fitq.format.codes import CodeChoice
from fitq.format.container import (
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


def test_file_part_streaming_and_writepool_bit_exact_parity(tmp_path: Path, monkeypatch):
    """Multi-shard pwrite + odd multi-chunk FilePart streaming is 100% byte-identical across DirectWriter, Writer, WritePool."""
    monkeypatch.setattr(writer_mod, "_STREAM_CHUNK_BYTES", 1009)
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
    assert scale_b > 1009 and data_b > 1009 and (data_b % 1009) != 0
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

    # DirectWriter with FilePart (multi-chunk streaming + short tail)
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

    # WritePool(procs=1) with plan sidecar + _put_source multi-chunk pwrite offset advancement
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
    from fitq.format.header import states_from_symbols
    from fitq.format.tables import pieces as tbl_pieces

    names = NAMES_01
    choice = CodeChoice("t4", "1x")
    R = 300
    g = torch.Generator().manual_seed(42 + d)
    E_tagged = torch.randn(R, d, generator=g, dtype=torch.float32)
    E_tagged[:, 0] = torch.arange(R, dtype=torch.float32)
    full_scales = torch.linspace(0.25, 2.0, R, dtype=torch.float16)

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
    """Missing/truncated FilePart raises HxFormatError; delete_sources removes only owned .bin sidecars, keeping unrelated siblings."""
    names = NAMES_01
    R, d = 128, 32
    E = torch.randn(R, d, generator=torch.Generator().manual_seed(11))
    name = "model.layers.1.engram.embed.weight"
    entry, data_key, scale_b, data_b = table_wire_spec(name, (R, d), "int8row", names, role="table")

    tdir = tmp_path / "TABLE.parts"
    tdir.mkdir()
    scale_p, data_p = tdir / "tbl.scale.bin", tdir / f"tbl.{data_key}.bin"
    unrelated_p = tdir / "tbl.backup.bin"
    unrelated_p.write_bytes(b"KEEP_ME")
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

    # Restore and confirm delete_sources cleans owned .pt/.plan.json/.bin ONLY, keeping tbl.backup.bin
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
    assert unrelated_p.read_bytes() == b"KEEP_ME"


def test_encode_tables_multiprocess_cooperation_crash_safety_and_claim_guards(tmp_path: Path, monkeypatch):
    """Multi-process shard cooperation, double-crash/shard-size reset safety, and foreign/corrupt claim diagnostics."""
    monkeypatch.setattr(assembly, "TABLE_SHARD_ROWS", 128)
    name = "model.layers.1.engram.embed.weight"
    E = torch.randn(320, 32, generator=torch.Generator().manual_seed(55), dtype=torch.bfloat16)
    tensor_path = tmp_path / "table_src.pt"
    torch.save(E, tensor_path)
    arch = SimpleNamespace(ck=_MemCheckpoint({name: E}))
    st = _FakeSettings()
    a_single = SimpleNamespace(table="int8row", table_choice="int8row", expert_workers=False)
    a_multi = SimpleNamespace(table="int8row", table_choice="int8row", expert_workers=True)

    # 1. Single-process reference bytes
    work_ref = tmp_path / "work_ref"
    (work_ref / "layers").mkdir(parents=True)
    assembly.encode_tables(
        arch, st, [name], a_single, "cpu", _DummyClock(),
        lambda s: ChunkStore(s, work=work_ref, log=lambda _m: None), lambda _m: None,
    )
    ref_tdir = work_ref / "layers" / "TABLE.parts"
    ref_scale = (ref_tdir / "embed.scale.bin").read_bytes()
    ref_u8 = (ref_tdir / "embed.u8.bin").read_bytes()
    ref_rec = load_source(ref_tdir / "embed.pt")[0]

    # 2. Real separate-process worker claims first shard deterministically, lead finishes remaining shards
    work_mp = tmp_path / "work_mp"
    tparts = work_mp / "layers" / "TABLE.parts"
    tparts.mkdir(parents=True)
    sdir = tparts / "embed.shards"
    sdir.mkdir()
    entry, data_key, scale_b, data_b = table_wire_spec(name, (320, 32), "int8row", NAMES_01, role="table")
    scale_st = tparts / "embed.scale.bin.staging"
    data_st = tparts / f"embed.{data_key}.bin.staging"
    assembly._ensure_staging_file(scale_st, scale_b)
    assembly._ensure_staging_file(data_st, data_b)
    (sdir / "manifest.json").write_text(json.dumps({
        "name": name, "key": "embed", "shape": [320, 32],
        "scale_staging": scale_st.name, "data_staging": data_st.name,
        "shard_rows": 128, "n_shards": 3,
    }), encoding="utf-8")

    # Spawn a distinct child process to encode exactly shard 0 [0:128] via work_table_shards
    worker_code = (
        "import os, sys, torch\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "from fitq.convert import assembly\n"
        "from fitq.format.container import NAMES_01\n"
        "E = torch.load(sys.argv[1], weights_only=False)\n"
        "name = sys.argv[2]\n"
        "tparts = Path(sys.argv[3])\n"
        "class _CK:\n"
        "    blocks = {}\n"
        "    def shape(self, _k): return tuple(E.shape)\n"
        "    def dtype(self, _k): return 'BF16'\n"
        "    def memmap(self, _k): return E.view(torch.uint16).numpy()\n"
        "class _ST:\n"
        "    def record_names(self): return NAMES_01.as_dict()\n"
        "logs = []\n"
        "assembly.work_table_shards(SimpleNamespace(ck=_CK()), _ST(), "
        "SimpleNamespace(table='int8row', table_choice='int8row'), 'cpu', tparts, logs.append, who=f'worker-{os.getpid()}')\n"
        "print(f'CHILD_PID={os.getpid()}')\n"
        "print('\\n'.join(logs))\n"
    )
    # Pre-claim shards 1 and 2 as lead (current PID, alive) so the child process deterministically takes ONLY shard 0!
    from fitq.convert.runtime.workers import claim_file
    assert claim_file(tparts / "embed.r128_256.claim")
    assert claim_file(tparts / "embed.r256_320.claim")
    proc = subprocess.run(
        [sys.executable, "-c", worker_code, str(tensor_path), name, str(tparts)],
        capture_output=True, text=True, check=True,
    )
    pid_line = next(l for l in proc.stdout.splitlines() if l.startswith("CHILD_PID="))
    child_pid = int(pid_line.split("=", 1)[1])
    assert child_pid != os.getpid()
    assert f"worker-{child_pid}: table embed shard 1/3 [0:128]" in proc.stdout
    assert "shard 2/3" not in proc.stdout and "shard 3/3" not in proc.stdout
    assert (sdir / "r0_128.done").is_file()
    assert not (sdir / "r128_256.done").exists()

    # Now lead runs encode_tables: reuses shard 0 from child process, finishes shards 1 & 2, commits exact bytes
    lead_logs: list[str] = []
    assembly.encode_tables(
        arch, st, [name], a_multi, "cpu", _DummyClock(),
        lambda s: ChunkStore(s, work=work_mp, log=lead_logs.append), lead_logs.append,
    )
    assert any("lead: table embed shard 2/3 [128:256]" in m for m in lead_logs)
    assert any("lead: table embed shard 3/3 [256:320]" in m for m in lead_logs)
    assert not any("lead: table embed shard 1/3" in m for m in lead_logs)
    assert (tparts / "embed.scale.bin").read_bytes() == ref_scale
    assert (tparts / "embed.u8.bin").read_bytes() == ref_u8
    assert load_source(tparts / "embed.pt")[0].sha256 == ref_rec.sha256
    assert plan_sidecar_path(tparts / "embed.pt").is_file()
    assert not sdir.exists()
    assert not list(tparts.glob("embed.*.claim"))

    # 3. Planted-fault: crash after tstore.save (missing .plan.json + leftover .shards/.claim) -> repaired cleanly
    plan_sidecar_path(tparts / "embed.pt").unlink()
    sdir.mkdir()
    (sdir / "r0_128.done").write_bytes(b"")
    (tparts / "embed.r0_128.claim").write_text('{"host":"old","pid":1}', encoding="utf-8")
    assembly.encode_tables(
        arch, st, [name], a_multi, "cpu", _DummyClock(),
        lambda s: ChunkStore(s, work=work_mp, log=lambda _m: None), lambda _m: None,
    )
    assert plan_sidecar_path(tparts / "embed.pt").is_file()
    assert not sdir.exists()
    assert not list(tparts.glob("embed.*.claim"))

    # 4. Planted-fault (Codex/Opus B1): crash after os.replace before tstore.save -> stale .done MUST NOT commit zeros
    work_c1 = tmp_path / "work_c1"
    tp_c1 = work_c1 / "layers" / "TABLE.parts"
    (tp_c1 / "embed.shards").mkdir(parents=True)
    # All .done markers remain, staging files were moved away, .pt was never written
    for r0, r1 in ((0, 128), (128, 256), (256, 320)):
        (tp_c1 / "embed.shards" / f"r{r0}_{r1}.done").write_bytes(b"")
    assembly.encode_tables(
        arch, st, [name], a_multi, "cpu", _DummyClock(),
        lambda s: ChunkStore(s, work=work_c1, log=lambda _m: None), lambda _m: None,
    )
    assert (tp_c1 / "embed.scale.bin").read_bytes() == ref_scale
    assert (tp_c1 / "embed.u8.bin").read_bytes() == ref_u8

    # 5. Planted-fault (Codex B2 / Opus B1): changed TABLE_SHARD_ROWS (128 -> 192) with surviving old manifest & markers
    work_c2 = tmp_path / "work_c2"
    tp_c2 = work_c2 / "layers" / "TABLE.parts"
    (tp_c2 / "embed.shards").mkdir(parents=True)
    assembly._ensure_staging_file(tp_c2 / "embed.scale.bin.staging", scale_b)
    assembly._ensure_staging_file(tp_c2 / f"embed.{data_key}.bin.staging", data_b)
    (tp_c2 / "embed.shards" / "manifest.json").write_text(json.dumps({
        "name": name, "key": "embed", "shape": [320, 32],
        "scale_staging": "embed.scale.bin.staging", "data_staging": f"embed.{data_key}.bin.staging",
        "shard_rows": 128, "n_shards": 3,
    }), encoding="utf-8")
    (tp_c2 / "embed.shards" / "r0_128.done").write_bytes(b"")
    with monkeypatch.context() as mp:
        mp.setattr(assembly, "TABLE_SHARD_ROWS", 192)
        assembly.encode_tables(
            arch, st, [name], a_multi, "cpu", _DummyClock(),
            lambda s: ChunkStore(s, work=work_c2, log=lambda _m: None), lambda _m: None,
        )
    assert (tp_c2 / "embed.scale.bin").read_bytes() == ref_scale
    assert (tp_c2 / "embed.u8.bin").read_bytes() == ref_u8

    # 6. Planted-fault (Codex B3): foreign-host & malformed claims fail loudly instead of hanging; dead local claim taken over
    work_c3 = tmp_path / "work_c3"
    tp_c3 = work_c3 / "layers" / "TABLE.parts"
    (tp_c3 / "embed.shards").mkdir(parents=True)
    assembly._ensure_staging_file(tp_c3 / "embed.scale.bin.staging", scale_b)
    assembly._ensure_staging_file(tp_c3 / f"embed.{data_key}.bin.staging", data_b)
    (tp_c3 / "embed.shards" / "manifest.json").write_text(json.dumps({
        "name": name, "key": "embed", "shape": [320, 32],
        "scale_staging": "embed.scale.bin.staging", "data_staging": f"embed.{data_key}.bin.staging",
        "shard_rows": 128, "n_shards": 3,
    }), encoding="utf-8")
    (tp_c3 / "embed.r0_128.claim").write_text(json.dumps({"host": "other-host.invalid", "pid": 999999}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="foreign-host claim"):
        assembly.encode_tables(
            arch, st, [name], a_multi, "cpu", _DummyClock(),
            lambda s: ChunkStore(s, work=work_c3, log=lambda _m: None), lambda _m: None,
        )
    # Corrupt claim -> fails loudly
    (tp_c3 / "embed.r0_128.claim").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable claim"):
        assembly.encode_tables(
            arch, st, [name], a_multi, "cpu", _DummyClock(),
            lambda s: ChunkStore(s, work=work_c3, log=lambda _m: None), lambda _m: None,
        )
    # Dead local PID claim -> taken over and completes with exact bytes
    import platform
    (tp_c3 / "embed.r0_128.claim").write_text(json.dumps({"host": platform.node(), "pid": 99999999}), encoding="utf-8")
    assembly.encode_tables(
        arch, st, [name], a_multi, "cpu", _DummyClock(),
        lambda s: ChunkStore(s, work=work_c3, log=lambda _m: None), lambda _m: None,
    )
    assert (tp_c3 / "embed.scale.bin").read_bytes() == ref_scale
    assert (tp_c3 / "embed.u8.bin").read_bytes() == ref_u8


def test_allow_converter_upgrade_gating_and_plan_signature(tmp_path: Path):
    """--allow-converter-upgrade resumes iff ONLY package.sha256 differs and old sig matches old inputs."""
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

    def _recompute_sig(inputs: dict) -> str:
        return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()

    # 1. Mutate ONLY package.sha256 and recompute a valid matching signature
    upgraded_state = json.loads(json.dumps(orig_state))
    old_pkg_sha = "a" * 64 if orig_state["inputs"]["package"]["sha256"] != "a" * 64 else "b" * 64
    upgraded_state["inputs"]["package"]["sha256"] = old_pkg_sha
    upgraded_sig = _recompute_sig(upgraded_state["inputs"])
    upgraded_state["sig"] = upgraded_sig
    state_p.write_text(json.dumps(upgraded_state), encoding="utf-8")

    # Without --allow-converter-upgrade -> refused
    with pytest.raises(SystemExit, match="package"):
        driver.main(base_argv)

    # With --allow-converter-upgrade -> accepted, preserves original sig & inputs, records upgrade
    driver.main([*base_argv, "--allow-converter-upgrade"])
    resumed_state = json.loads(state_p.read_text(encoding="utf-8"))
    assert resumed_state["sig"] == upgraded_sig
    assert resumed_state["inputs"]["package"]["sha256"] == old_pkg_sha
    assert len(resumed_state.get("converter_upgrades", [])) == 1
    assert resumed_state["converter_upgrades"][0]["from"]["sha256"] == old_pkg_sha

    # 2. Version-only change (sha256 unchanged) -> refused EVEN WITH --allow-converter-upgrade
    ver_only = json.loads(json.dumps(orig_state))
    ver_only["inputs"]["package"]["version"] = "9.9.9"
    ver_only["sig"] = _recompute_sig(ver_only["inputs"])
    state_p.write_text(json.dumps(ver_only), encoding="utf-8")
    with pytest.raises(SystemExit, match="package"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 3. Missing package object -> refused
    no_pkg = json.loads(json.dumps(orig_state))
    no_pkg["inputs"]["package"] = None
    no_pkg["sig"] = _recompute_sig(no_pkg["inputs"])
    state_p.write_text(json.dumps(no_pkg), encoding="utf-8")
    with pytest.raises(SystemExit, match="package"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 4. Inconsistent old sig vs old inputs -> refused
    bad_sig = json.loads(json.dumps(upgraded_state))
    bad_sig["sig"] = "0" * 64
    state_p.write_text(json.dumps(bad_sig), encoding="utf-8")
    with pytest.raises(SystemExit, match="package"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 5. Missing non-package key (e.g. None vs absent) -> refused
    miss_key = json.loads(json.dumps(upgraded_state))
    miss_key["inputs"].pop("mtp_code", None)
    miss_key["sig"] = _recompute_sig(miss_key["inputs"])
    state_p.write_text(json.dumps(miss_key), encoding="utf-8")
    with pytest.raises(SystemExit, match="mtp_code"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 6. Non-package key mutation (recipe) -> refused
    bad_recipe = json.loads(json.dumps(upgraded_state))
    bad_recipe["inputs"]["recipe"] = {**bad_recipe["inputs"]["recipe"], "damp": 999.0}
    bad_recipe["sig"] = _recompute_sig(bad_recipe["inputs"])
    state_p.write_text(json.dumps(bad_recipe), encoding="utf-8")
    with pytest.raises(SystemExit, match="recipe"):
        driver.main([*base_argv, "--allow-converter-upgrade"])

    # 7. quantize.plan_signature invariance and forwarding to convert argv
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
