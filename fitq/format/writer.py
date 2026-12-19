# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ container encoders and writers (``Writer``, ``DirectWriter``, ``WritePool``, ``write``)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fitq.format import blockfp
from fitq.format.header import (
    ALIGN,
    BLOCK_KINDS,
    COMMON_KEYS,
    FILE_EXT,
    FORMAT_MAGIC,
    FORMAT_NAME,
    FORMAT_VERSION,
    KIND_KEYS,
    KINDS_02,
    MATRIX_KINDS,
    NAMES_01,
    PLAN_SIDECAR_FORMAT,
    PREFIX_BYTES,
    RETIRED_10,
    STATS_NAME,
    TILE,
    WEIGHTS_NAME,
    WRITE_SNAPSHOTS,
    WRITER_META_KEYS,
    WRITER_META_KEYS_10,
    HxFormatError,
    Names,
    _HEX64_RE,
    _align,
    _as_bytes,
    _check_little_endian,
    _check_matrix_rot,
    _check_refs,
    _check_scale,
    _check_shape16,
    _check_snapshot,
    _close_checks,
    _code_fields,
    _dtype_names,
    _dtypes,
    _int,
    _layer_of_key,
    _layout,
    _padded_header_len,
    _payload_end,
    _pow2,
    _sign_bytes,
    _states_int64,
    _u32_bytes,
    canonical_json,
    check_and_pack_rings,
    check_and_pack_rows,
    check_and_pack_split_rings,
    check_and_pack_split_rows,
    check_and_pack_split_streams,
    check_and_pack_streams,
    check_partial,
    code_choice,
    header10_text,
    pack_signs,
    part_sizes,
    record_choice,
    record_fields,
    split_ring_words,
    stored_signature10,
    stored_unit,
    stored_weights_sha256,
    torch,
    words_per_stream,
)
from fitq.format.records import (
    ExactTensor,
    MXFP8Tensor,
    NVFP4Tensor,
    PackedTensor,
    Plain6Tensor,
    Plain8Tensor,
    SignVector,
)
from fitq.format.tables import (
    PACKED_ROW_KINDS,
    TABLE_KINDS,
    TableRowsTensor,
    pack_u6,
    packed_row_kind,
    pieces,
    row_words,
)


_STREAM_CHUNK_BYTES = 64 << 20


@dataclass
class FilePart:
    """Disk-backed byte payload for a ``PrepackedRecord`` part (streamed in bounded chunks, zero full-part RAM copy)."""
    path: str
    nbytes: int


@dataclass
class PrepackedRecord:
    """A container record already validated, bit-packed into little-endian wire bytes, and SHA-256 hashed (T1.3a).

    Eliminates double bit-packing and double SHA-256 across ``WritePool.plan()`` / ``WritePool.put()`` and
    ``DirectWriter.plan()`` / ``DirectWriter.put()`` while producing a 100% byte-identical ``.fitq`` file.
    """
    name: str
    entry: dict
    parts: dict
    sha256: str
    record_name: str | None = None
    names_meta: dict | None = None
    stats: dict = field(default_factory=dict)

    @property
    def tensor_sha256(self) -> str:
        return self.sha256


PackedRecord = PrepackedRecord


def _encode_table(rec: TableRowsTensor, names: Names) -> tuple[str, dict, dict]:
    name, kind = rec.name, rec.kind
    if kind not in TABLE_KINDS:
        raise HxFormatError(f"{name}: table kind {kind!r}; one of {TABLE_KINDS}")
    if len(rec.shape) != 2 or any(not _int(x) or x <= 0 for x in rec.shape):
        raise HxFormatError(f"{name}: table shape {tuple(rec.shape)} must be [R, d] of positive ints")
    R, d = rec.shape
    if kind != "int8row" and d % 16:
        raise HxFormatError(f"{name}: {kind} row length d = {d} must be a multiple of 16")
    _check_scale(name, "scale", rec.scale, R)
    e = dict(kind=kind, shape=[R, d], layer=names.layer_of(name), role=rec.role)
    if kind in PACKED_ROW_KINDS:
        if rec.code is None:
            raise HxFormatError(f"{name}: {kind} needs a code")
        cc, ce = _code_fields(name, rec.code)
        if kind == "packed4row" and cc.bits_per_weight != 4:
            raise HxFormatError(f"{name}: {kind} with {cc.name} ({cc.bits_per_weight} bits): packed4row is legacy 4-bit only")
        e.update(ce)
        packed_w = (check_and_pack_split_rows(name, rec.data, cc, R, d) if cc.pm.is_split
                    else check_and_pack_rows(name, rec.data, cc.L, cc.kS, cc.V, R, d))
        data = ("streams", _u32_bytes(packed_w))
    else:
        if rec.code is not None:
            raise HxFormatError(f"{name}: {kind} has no code")
        if rec.data.dtype != torch.uint8 or tuple(rec.data.shape) != (R, d):
            raise HxFormatError(f"{name}: {kind} data must be uint8 [{R}, {d}], got {rec.data.dtype} "
                                f"{tuple(rec.data.shape)}")
        if kind == "int8row":
            data = ("u8", _as_bytes(rec.data))
        else:
            if bool((rec.data > 63).any()):
                raise HxFormatError(f"{name}: int6-row value above 63")
            data = ("u6", _as_bytes(pack_u6(rec.data.cpu())))
    return name, e, {"scale": _as_bytes(rec.scale), data[0]: data[1]}


def _encode_block(rec, names: Names) -> tuple[str, dict, dict]:
    """nvfp4 / mxfp8 (SPEC §5.10 / §5.11): the shipped bytes, checked (shape, byte counts, the refusals of
    fitq.format.blockfp.check_bytes)"""
    name, nv = rec.name, isinstance(rec, NVFP4Tensor)
    kind = "nvfp4" if nv else "mxfp8"
    if len(rec.shape) != 2:
        raise HxFormatError(f"{name}: {kind} shape {tuple(rec.shape)} must be [N, K]")
    N, K = int(rec.shape[0]), int(rec.shape[1])
    try:
        blockfp.check_shape(kind, N, K, name)
    except blockfp.BlockFPError as e:
        raise HxFormatError(str(e)) from None
    dcols, blk = (K // 2, 16) if nv else (K, 32)
    for what, t, cols in (("data", rec.data, dcols), ("scale", rec.scale, K // blk)):
        if t.dtype != torch.uint8 or tuple(t.shape) != (N, cols):
            raise HxFormatError(f"{name}: {kind} {what} must be uint8 [{N}, {cols}], got {t.dtype} {tuple(t.shape)}")
    d, s = _as_bytes(rec.data), _as_bytes(rec.scale)
    ts = float(rec.tensor_scale) if nv else None
    try:
        blockfp.check_bytes(kind, d.reshape(N, dcols), s.reshape(N, K // blk), ts, None if nv else rec.elem, name)
    except blockfp.BlockFPError as e:
        raise HxFormatError(str(e)) from None
    if not _int(rec.layer) or rec.layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {rec.layer!r}, the name gives {names.layer_of(name)}")
    e = dict(kind=kind, shape=[N, K], layer=rec.layer, role=rec.role)
    if nv:
        e["tensor_scale"] = ts
        return name, e, {"fp4": d, "scale": s}
    e["elem"] = rec.elem
    return name, e, {"fp8": d, "scale": s}


def _part_view(buf) -> memoryview:
    """Contiguous byte ``memoryview`` of a prepacked part (bytes, bytearray, memoryview, numpy array, or torch Tensor)."""
    if isinstance(buf, memoryview):
        return buf.cast("B") if buf.c_contiguous else memoryview(buf.tobytes())
    if isinstance(buf, (bytes, bytearray)):
        return memoryview(buf).cast("B")
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
        return memoryview(arr).cast("B")
    if hasattr(buf, "detach") and hasattr(buf, "cpu"):
        t = buf.detach().cpu().contiguous()
        arr = t.view(torch.uint8).reshape(-1).numpy()
        return memoryview(arr).cast("B")
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _part_nbytes(buf) -> int:
    if isinstance(buf, FilePart):
        return int(buf.nbytes)
    if isinstance(buf, (bytes, bytearray)):
        return len(buf)
    if isinstance(buf, memoryview):
        return buf.nbytes
    if isinstance(buf, np.ndarray):
        return int(buf.nbytes)
    if hasattr(buf, "numel") and hasattr(buf, "element_size"):
        return int(buf.numel()) * int(buf.element_size())
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _part_u8(buf) -> np.ndarray:
    if isinstance(buf, FilePart):
        fp = Path(buf.path)
        if not fp.is_file():
            raise HxFormatError(f"FilePart path does not exist: {fp}")
        st_sz = fp.stat().st_size
        if st_sz != buf.nbytes:
            raise HxFormatError(f"FilePart {fp} has {st_sz} bytes, expected {buf.nbytes}")
        if buf.nbytes == 0:
            return np.empty(0, dtype=np.uint8)
        return np.memmap(fp, dtype=np.uint8, mode="r")
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf).view(np.uint8).reshape(-1)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(_part_view(buf), dtype=np.uint8)
    if hasattr(buf, "detach") and hasattr(buf, "cpu"):
        t = buf.detach().cpu().contiguous()
        return t.view(torch.uint8).reshape(-1).numpy()
    raise HxFormatError(f"unsupported prepacked part buffer type: {type(buf).__name__}")


def _stream_part(buf, write_fn, hasher=None) -> None:
    """Stream ``buf`` into ``write_fn(memoryview)`` (updating optional ``hasher``) without materializing ``FilePart`` in RAM."""
    if isinstance(buf, FilePart):
        fp = Path(buf.path)
        total = 0
        try:
            with open(fp, "rb") as fh:
                while True:
                    chunk = fh.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    mv = memoryview(chunk)
                    if hasher is not None:
                        hasher.update(mv)
                    write_fn(mv)
                    total += len(chunk)
        except OSError as e:
            raise HxFormatError(f"FilePart {fp}: read failed: {e}") from None
        if total != buf.nbytes:
            raise HxFormatError(f"FilePart {fp}: read {total} bytes, expected {buf.nbytes}")
        return
    b = _part_view(buf)
    if hasher is not None:
        hasher.update(b)
    write_fn(b)


def _check_prepacked_meta(rec: PrepackedRecord, names: Names) -> dict[str, int]:
    """Validate a ``PrepackedRecord``'s metadata, names namespace, SHA-256 spelling, and part byte counts."""
    if not isinstance(rec.name, str) or not rec.name:
        raise HxFormatError(f"PrepackedRecord: invalid tensor name {rec.name!r}")
    if not isinstance(rec.entry, dict):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.entry must be a dict")
    if not isinstance(rec.parts, dict):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.parts must be a dict")
    if rec.names_meta != names.meta():
        raise HxFormatError(
            f"{rec.name}: PrepackedRecord names {rec.names_meta!r} differ from writer names {names.meta()!r}"
        )
    if not isinstance(rec.sha256, str) or not _HEX64_RE.match(rec.sha256):
        raise HxFormatError(f"{rec.name}: PrepackedRecord.sha256 must be 64 lowercase hex chars, got {rec.sha256!r}")
    for p, v in rec.parts.items():
        if isinstance(v, FilePart):
            if not isinstance(v.path, str) or not v.path:
                raise HxFormatError(f"{rec.name}: FilePart {p!r} has invalid path {v.path!r}")
            if not isinstance(v.nbytes, int) or isinstance(v.nbytes, bool) or v.nbytes < 0:
                raise HxFormatError(f"{rec.name}: FilePart {p!r} has invalid nbytes {v.nbytes!r}")
            fp = Path(v.path)
            if not fp.is_file():
                raise HxFormatError(f"{rec.name}: FilePart {p!r} path {fp} does not exist")
            st_sz = fp.stat().st_size
            if st_sz != v.nbytes:
                raise HxFormatError(f"{rec.name}: FilePart {p!r} {fp} has {st_sz} bytes, expected {v.nbytes}")
    want_sizes = part_sizes(rec.entry)
    have_sizes = {p: _part_nbytes(v) for p, v in rec.parts.items()}
    if have_sizes != want_sizes:
        raise HxFormatError(f"{rec.name}: PrepackedRecord part sizes {have_sizes} != format-rule sizes {want_sizes}")
    return have_sizes


def encode_record(rec, names: Names = NAMES_01) -> tuple[str, dict, dict]:
    """(name, header entry without parts, {part name: uint8 bytes}) of a record, after every writer check. names: the
    file's record names (the `layer` field follows them)."""
    if isinstance(rec, PrepackedRecord):
        _check_prepacked_meta(rec, names)
        return rec.name, dict(rec.entry), {p: _part_u8(v) for p, v in rec.parts.items()}
    if isinstance(rec, PackedTensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        cc, ce = _code_fields(name, rec.code)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N)
        e = dict(kind="packed", shape=[N, K], **ce)
        packed_w = (check_and_pack_split_streams(name, rec.states, cc, N, K) if cc.pm.is_split
                    else check_and_pack_streams(name, rec.states, cc.L, cc.kS, cc.V, N, K))
        parts = {"streams": _u32_bytes(packed_w)}
    elif isinstance(rec, Plain8Tensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N)
        if rec.u8.dtype != torch.uint8 or tuple(rec.u8.shape) != (N, K):
            raise HxFormatError(f"{name}: u8 must be uint8 [{N}, {K}], got {rec.u8.dtype} {tuple(rec.u8.shape)}")
        e = dict(kind="plain8", shape=[N, K])
        parts = {"u8": _as_bytes(rec.u8)}
    elif isinstance(rec, Plain6Tensor):
        name = rec.name
        N, K = _check_shape16(name, rec.shape)
        _check_matrix_rot(name, rec, N, K)
        _check_scale(name, "s_row", rec.s_row, N)
        if rec.u6.dtype != torch.uint8 or tuple(rec.u6.shape) != (N, K):
            raise HxFormatError(f"{name}: u6 must be uint8 [{N}, {K}], got {rec.u6.dtype} {tuple(rec.u6.shape)}")
        if bool((rec.u6 > 63).any()):
            raise HxFormatError(f"{name}: plain 6-bit value above 63")
        e = dict(kind="plain6", shape=[N, K])
        parts = {"u6": _as_bytes(pack_u6(rec.u6.cpu()))}
    elif isinstance(rec, TableRowsTensor):
        return _encode_table(rec, names)
    elif isinstance(rec, ExactTensor):
        name = rec.name
        dnames = _dtype_names()
        if rec.tensor.dtype not in dnames:
            raise HxFormatError(f"{name}: dtype {rec.tensor.dtype} has no safetensors name")
        if rec.tensor.numel() == 0:
            raise HxFormatError(f"{name}: a tensor with zero elements cannot be stored (shape "
                                f"{list(rec.tensor.shape)})")
        return name, dict(kind="exact", shape=list(rec.tensor.shape), dtype=dnames[rec.tensor.dtype],
                          layer=names.layer_of(name), role=rec.role), {"data": _as_bytes(rec.tensor)}
    elif isinstance(rec, SignVector):
        name = rec.key
        n = rec.neg.numel()
        if rec.neg.dtype != torch.bool or rec.neg.dim() != 1 or n == 0:
            raise HxFormatError(f"{name}: sign vector must be bool [n > 0], got {rec.neg.dtype} {tuple(rec.neg.shape)}")
        if not (_pow2(rec.block) and n % rec.block == 0):
            raise HxFormatError(f"{name}: block {rec.block} is not a power of two dividing n = {n}")
        return name, dict(kind="signs", shape=[n], n=n, block=int(rec.block), layer=_layer_of_key(name),
                          role="signs"), {"bits": pack_signs(rec.neg)}
    elif isinstance(rec, (NVFP4Tensor, MXFP8Tensor)):
        return _encode_block(rec, names)
    else:
        raise HxFormatError(f"not a record of fitq.format.records: {type(rec).__name__}")
    # packed / plain8 / plain6 common tail
    if not _int(rec.layer) or rec.layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {rec.layer!r}, the name gives {names.layer_of(name)} (layer l only for "
                            f"'{names.layers}<l>.' names, else -1)")
    e.update(layer=rec.layer, role=rec.role, rot_in=int(rec.rot_in), rot_out=int(rec.rot_out), sign_in=rec.sign_in)
    parts["s_row"] = _as_bytes(rec.s_row)
    if rec.rot_out > 1:
        parts["out_signs"] = pack_signs(rec.out_neg)
    return name, e, parts


_OWNED_ENCODED_PARTS = frozenset(("streams", "out_signs", "bits", "u6"))


def _part_to_tensor(v, *, owned: bool = False):
    """Wrap a freshly-allocated contiguous writable uint8 array with zero copy; copy aliased buffers for isolation."""
    if owned and isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.flags.c_contiguous and v.flags.writeable:
        return torch.from_numpy(v)
    return torch.from_numpy(np.array(v, dtype=np.uint8, copy=True))


def pack_record(rec, names: Names = NAMES_01) -> PrepackedRecord:
    """Validate, bit-pack, and SHA-256 hash a record ONCE into a ``PrepackedRecord`` (T1.3a).

    Idempotent on an existing ``PrepackedRecord`` (re-checks metadata without re-packing or re-hashing).
    """
    if isinstance(rec, PrepackedRecord):
        _check_prepacked_meta(rec, names)
        return rec
    name, e, parts = encode_record(rec, names)
    sha = _parts_sha256(parts)
    t_parts = {p: _part_to_tensor(v, owned=(p in _OWNED_ENCODED_PARTS)) for p, v in parts.items()}
    return PrepackedRecord(
        name=name,
        entry=e,
        parts=t_parts,
        sha256=sha,
        record_name=getattr(rec, "name", None),
        names_meta=names.meta(),
        stats=dict(getattr(rec, "stats", None) or {}),
    )


def pack_packed_matrix_u32(
    name: str,
    layer: int,
    shape: tuple[int, int],
    code: dict,
    streams_u32,
    s_row,
    sign_in: str | None,
    rot_in: int,
    out_neg,
    rot_out: int,
    role: str = "",
    stats: dict | None = None,
    names: Names = NAMES_01,
    *,
    tensor_sha256: str | None = None,
) -> PrepackedRecord:
    """Build a ``PrepackedRecord`` directly from already bit-packed little-endian ``uint32`` ``streams_u32``,
    bypassing intermediate ``int64`` states and CPU ring bit-packing completely (T1.3a)."""
    _check_little_endian()
    N, K = _check_shape16(name, shape)
    cc, ce = _code_fields(name, code)
    if not (_pow2(rot_in) and K % rot_in == 0):
        raise HxFormatError(f"{name}: rot_in {rot_in} is not a power of two dividing K = {K}")
    if not (_pow2(rot_out) and N % rot_out == 0):
        raise HxFormatError(f"{name}: rot_out {rot_out} is not a power of two dividing N = {N}")
    if (sign_in is None) != (rot_in == 1):
        raise HxFormatError(f"{name}: sign_in {sign_in!r} with rot_in {rot_in} (signs iff rot_in > 1)")
    if (out_neg is None) != (rot_out == 1):
        raise HxFormatError(f"{name}: out_neg {'missing' if out_neg is None else 'given'} with rot_out {rot_out}")
    if out_neg is not None and (out_neg.dtype != torch.bool or tuple(out_neg.shape) != (N,)):
        raise HxFormatError(f"{name}: out_neg must be bool [{N}], got {out_neg.dtype} {tuple(out_neg.shape)}")
    _check_scale(name, "s_row", s_row, N)
    if not _int(layer) or layer != names.layer_of(name):
        raise HxFormatError(f"{name}: layer {layer!r}, the name gives {names.layer_of(name)}")
    e = dict(kind="packed", shape=[N, K], **ce)
    e.update(layer=layer, role=role, rot_in=int(rot_in), rot_out=int(rot_out), sign_in=sign_in)
    want_stream_bytes = (N // TILE) * (K // TILE) * 4 * words_per_stream(cc.V, cc.kS)
    streams_owned = False
    if isinstance(streams_u32, np.ndarray):
        if streams_u32.dtype == np.uint32:
            s_bytes = _u32_bytes(streams_u32)
            streams_owned = True
        else:
            s_bytes = _part_u8(streams_u32)
    else:
        s_bytes = _part_u8(streams_u32)
    if s_bytes.nbytes != want_stream_bytes:
        raise HxFormatError(f"{name}: prepacked streams has {s_bytes.nbytes} bytes, expected {want_stream_bytes}")
    parts: dict[str, np.ndarray] = {"streams": s_bytes, "s_row": _as_bytes(s_row)}
    if rot_out > 1:
        parts["out_signs"] = pack_signs(out_neg)
    if tensor_sha256 is not None:
        if not isinstance(tensor_sha256, str) or not _HEX64_RE.match(tensor_sha256):
            raise HxFormatError(f"{name}: tensor_sha256 must be 64 lowercase hex chars, got {tensor_sha256!r}")
        sha = tensor_sha256
    else:
        sha = _parts_sha256(parts)
    t_parts = {
        p: _part_to_tensor(v, owned=(p == "out_signs" or (p == "streams" and streams_owned)))
        for p, v in parts.items()
    }
    rec = PrepackedRecord(
        name=name,
        entry=e,
        parts=t_parts,
        sha256=sha,
        record_name=name,
        names_meta=names.meta(),
        stats=dict(stats or {}),
    )
    _check_prepacked_meta(rec, names)
    return rec


def plan_sidecar_path(path) -> Path:
    """Path of the lightweight metadata-only plan sidecar beside a work-directory source file."""
    return Path(str(path) + ".plan.json")


def write_plan_sidecar(path, recs: list[PrepackedRecord], names: Names = NAMES_01) -> Path:
    """Atomically write ``<path>.plan.json`` containing entry metadata, part sizes, and SHA-256s so
    ``WritePool.plan()`` never reads payload bytes from ``<path>``."""
    src = Path(path)
    st = src.stat()
    meta_recs = []
    for rec in recs:
        if not isinstance(rec, PrepackedRecord):
            raise HxFormatError(f"write_plan_sidecar: expected PrepackedRecord, got {type(rec).__name__}")
        sizes = _check_prepacked_meta(rec, names)
        meta_recs.append({
            "name": rec.name,
            "entry": rec.entry,
            "sizes": sizes,
            "sha256": rec.sha256,
            "record_name": rec.record_name,
        })
    sc_path = plan_sidecar_path(src)
    tmp = sc_path.with_name(f".{sc_path.name}.tmp.{os.getpid()}")
    payload = {
        "format": PLAN_SIDECAR_FORMAT,
        "source_size": int(st.st_size),
        "source_mtime_ns": int(st.st_mtime_ns),
        "names": names.meta(),
        "records": meta_recs,
    }
    tmp.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    os.replace(tmp, sc_path)
    return sc_path


def save_prepacked_source(
    path,
    records,
    *,
    stats: dict | None = None,
    names: Names = NAMES_01,
    write_sidecar: bool = True,
    as_dict: bool | None = None,
) -> Path:
    """Pack records ONCE into ``PrepackedRecord`` objects, atomically save ``path``, and optionally write its
    lightweight ``<path>.plan.json`` sidecar for metadata-only ``WritePool.plan()`` (T1.3a)."""
    src = Path(path)
    src.parent.mkdir(parents=True, exist_ok=True)
    is_single = not isinstance(records, (list, tuple))
    rec_list = [records] if is_single else list(records)
    n_unpack = sum(1 for r in rec_list if not isinstance(r, PrepackedRecord))
    if n_unpack > 1:
        from concurrent.futures import ThreadPoolExecutor

        workers = min(8, os.cpu_count() or 1, len(rec_list))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                packed = list(ex.map(lambda r: pack_record(r, names), rec_list))
        else:
            packed = [pack_record(r, names) for r in rec_list]
    else:
        packed = [pack_record(r, names) for r in rec_list]
    save_as_dict = (not is_single or stats is not None) if as_dict is None else bool(as_dict)
    obj = {"records": packed, "stats": dict(stats or {})} if save_as_dict else packed[0]
    tmp = src.with_name(f".{src.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, src)
    if write_sidecar:
        write_plan_sidecar(src, packed, names)
    return src


class _WriterPhase(str, Enum):
    ADDING = "adding"
    CLOSED = "closed"
    ABORTED = "aborted"


class Writer:
    """Incremental writer: add() packs one record and appends its parts to a spool file in `spool_dir` (host memory
    O(one record)); close(meta) writes the final file (header + parts in the format's order, copied from the spool)
    and removes the spool. The final file appears under `path` only when complete (written as <path>.partial, then
    renamed). names: the file's record names (meta.names, SPEC §4.2.3; the 0.1 names by default)."""

    def __init__(self, path, spool_dir, names: Names = NAMES_01):
        _check_little_endian()
        self.path = Path(path)
        if self.path.suffix != FILE_EXT:
            raise HxFormatError(f"output {self.path}: the file extension must be {FILE_EXT}")
        sd = Path(spool_dir)
        sd.mkdir(parents=True, exist_ok=True)
        self.spool_path = sd / f"{self.path.name}.{os.getpid()}.spool"
        self._spool = open(self.spool_path, "w+b")
        self._pos = 0
        self._phase = _WriterPhase.ADDING
        self.names = names
        self.entries: dict = {}    # name -> header entry without parts
        self.spool: dict = {}      # name -> {part: (spool offset, nbytes)}
        self.hashes: dict = {}

    def _require(self, expected: _WriterPhase, op: str) -> None:
        if self._phase != expected:
            raise HxFormatError(f"Writer.{op}() in phase {self._phase.value!r} (expected {expected.value!r})")

    def add(self, rec):
        self._require(_WriterPhase.ADDING, "add")
        pre_sha = rec.sha256 if isinstance(rec, PrepackedRecord) else None
        name, e, parts = encode_record(rec, self.names)
        if name in self.entries:
            raise HxFormatError(f"tensor {name!r} added twice")
        h = hashlib.sha256()
        loc = {}
        for p in sorted(parts):
            b = parts[p]
            pad = _align(self._pos) - self._pos
            if pad:
                self._spool.write(b"\0" * pad)
                self._pos += pad
            self._spool.write(memoryview(b))
            h.update(memoryview(b))
            loc[p] = (self._pos, b.nbytes)
            self._pos += b.nbytes
        digest = h.hexdigest()
        if pre_sha is not None and digest != pre_sha:
            raise HxFormatError(f"{name}: PrepackedRecord bytes differ from its recorded sha256")
        self.entries[name] = e
        self.spool[name] = loc
        self.hashes[name] = digest

    def _check_refs(self):
        _check_refs(self.entries)

    def close(self, meta: dict) -> dict:
        """Writes the file; returns {'path', 'file_bytes', 'signature'}."""
        self._require(_WriterPhase.ADDING, "close")
        _close_checks(self.entries, meta, str(self.path), self.names)
        sizes = {n: {p: nb for p, (_, nb) in loc.items()} for n, loc in self.spool.items()}
        text, H, total, offs, sig = _layout(self.entries, sizes, self.hashes, meta)
        order = sorted((offs[n][p], so, nb) for n, loc in self.spool.items() for p, (so, nb) in loc.items())
        tmp = self.path.with_name(self.path.name + ".partial")
        self._spool.flush()
        try:
            with open(tmp, "wb") as f:
                f.write(FORMAT_MAGIC + FORMAT_VERSION.to_bytes(4, "little") + H.to_bytes(8, "little"))
                f.write(text + b" " * (H - len(text)))
                pos = 0
                for off, so, nb in order:
                    if off > pos:
                        f.write(b"\0" * (off - pos))
                    self._spool.seek(so)
                    left = nb
                    while left:
                        chunk = self._spool.read(min(left, 1 << 26))
                        if not chunk:
                            raise HxFormatError(f"spool {self.spool_path} ended early")
                        f.write(chunk)
                        left -= len(chunk)
                    pos = off + nb
                f.flush()
                os.fsync(f.fileno())
            if tmp.stat().st_size != total:
                raise HxFormatError(f"{tmp}: wrote {tmp.stat().st_size} bytes, expected {total}")
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if not self._spool.closed:
            self._spool.close()
        if self.spool_path.exists():
            self.spool_path.unlink()
        self._phase = _WriterPhase.CLOSED
        return dict(path=str(self.path), file_bytes=total, signature=sig)

    def abort(self):
        """Closes and removes the spool (idempotent; also after a failed close)."""
        if not self._spool.closed:
            self._spool.close()
        if self.spool_path.exists():
            self.spool_path.unlink()
        if self._phase == _WriterPhase.ADDING:
            self._phase = _WriterPhase.ABORTED


def _parts_sha256(parts: dict) -> str:
    h = hashlib.sha256()
    for p in sorted(parts):
        v = parts[p]
        if isinstance(v, FilePart):
            _stream_part(v, lambda _mv: None, h)
        else:
            h.update(memoryview(v))
    return h.hexdigest()


def _reuse_hit(reuse, rec, names: Names = NAMES_01):
    """(name, (entry, part sizes, sha256, REF offsets)) when --write-reuse's index holds this very record (and the
    reference file has this file's record names), else None."""
    if reuse is None or reuse.names != names:
        return None
    from fitq.convert.reuse import record_key
    name = rec.key if isinstance(rec, SignVector) else getattr(rec, "name", None)
    hit = reuse.hit(name, record_key(rec, reuse.wv)) if name is not None else None
    return None if hit is None else (name, hit)


class _DirectPhase(str, Enum):
    PLANNING = "planning"
    WRITING = "writing"
    FINISHED = "finished"
    ABORTED = "aborted"


class DirectWriter:
    """Writer for files too large to write twice (Flash-Next: ~200 GB on one hard disk): no spool. The caller passes
    the SAME records twice: plan(rec) for every record (encoded for sizes and sha256 only, nothing written), then
    begin(meta) lays out and writes the header into <path>.partial, then put(rec) for every record in any order (each
    part written once at its final offset; its bytes must hash as planned), then finish() checks that every planned
    record was put, sizes the file, re-reads its header and renames it to <path>. Same bytes as Writer for the same
    records and meta (one layout rule, _layout). A killed process leaves only <path>.partial (never <path>); a rerun
    starts it again. names: as Writer."""

    def __init__(self, path, names: Names = NAMES_01, *, reuse=None, verify_prepacked: bool = True):
        _check_little_endian()
        self.path = Path(path)
        if self.path.suffix != FILE_EXT:
            raise HxFormatError(f"output {self.path}: the file extension must be {FILE_EXT}")
        self.tmp = self.path.with_name(self.path.name + ".partial")
        self.entries: dict = {}
        self.sizes: dict = {}
        self.hashes: dict = {}
        self._f = None
        self._phase = _DirectPhase.PLANNING
        self._put: set = set()
        self.names = names
        self.verify_prepacked = bool(verify_prepacked)
        from fitq.convert.reuse import load as reuse_load   # --write-reuse INDEX (fitq.convert.reuse): None = encode every record
        self.reuse_path = None if reuse is None else str(reuse)
        self.reuse = reuse_load(reuse)

    def _require(self, expected: _DirectPhase, op: str) -> None:
        if self._phase != expected:
            raise HxFormatError(f"DirectWriter.{op}() in phase {self._phase.value!r} (expected {expected.value!r})")

    def plan(self, rec) -> str:
        self._require(_DirectPhase.PLANNING, "plan")
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            return self.plan_planned(rec.name, dict(rec.entry), sizes, rec.sha256)
        hit = _reuse_hit(self.reuse, rec, self.names)
        if hit is not None:
            return self.plan_planned(hit[0], *hit[1][:3])
        name, e, parts = encode_record(rec, self.names)
        return self.plan_planned(name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts))

    def plan_planned(self, name: str, e: dict, sizes: dict, sha: str) -> str:
        """plan() of a record encoded elsewhere (WritePool): its entry, part sizes and sha256; plan()'s checks."""
        if self._phase != _DirectPhase.PLANNING:
            raise HxFormatError(f"{name}: plan() in phase {self._phase.value!r} (expected 'planning')")
        if name in self.entries:
            raise HxFormatError(f"tensor {name!r} added twice")
        self.entries[name] = e
        self.sizes[name] = dict(sizes)
        self.hashes[name] = sha
        return name

    def _check_put(self, name: str):
        self._require(_DirectPhase.WRITING, "put")
        if name not in self.entries or name in self._put:
            raise HxFormatError(f"tensor {name!r} {'not planned' if name not in self.entries else 'put twice'}")

    def begin(self, meta: dict) -> dict:
        """Lays out the file and writes its prefix + header into <path>.partial; returns {'file_bytes', 'signature'}."""
        self._require(_DirectPhase.PLANNING, "begin")
        _close_checks(self.entries, meta, str(self.path), self.names)
        text, H, self.total, self.offs, self.signature = _layout(self.entries, self.sizes, self.hashes, meta)
        self.base = PREFIX_BYTES + H
        self.header = FORMAT_MAGIC + FORMAT_VERSION.to_bytes(4, "little") + H.to_bytes(8, "little") + text \
            + b" " * (H - len(text))
        self._f = open(self.tmp, "wb")   # truncates a killed run's .partial
        try:
            self._f.write(self.header)
        except BaseException:
            self._f.close()
            self._f = None
            raise
        self._phase = _DirectPhase.WRITING
        return dict(file_bytes=self.total, signature=self.signature)

    def put(self, rec) -> str:
        self._require(_DirectPhase.WRITING, "put")
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, self.names)
            name = rec.name
            self._check_put(name)
            if rec.entry != self.entries[name] or sizes != self.sizes[name] or rec.sha256 != self.hashes[name]:
                raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
            h = hashlib.sha256() if self.verify_prepacked else None
            for p in sorted(rec.parts):
                self._f.seek(self.base + self.offs[name][p])
                _stream_part(rec.parts[p], self._f.write, h)
            if h is not None and h.hexdigest() != self.hashes[name]:
                raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
            self._put.add(name)
            return name
        hit = _reuse_hit(self.reuse, rec, self.names)
        if hit is not None:
            name, (e, sizes, sha, _) = hit
            self._check_put(name)
            if e != self.entries[name] or sizes != self.sizes[name] or sha != self.hashes[name]:
                raise HxFormatError(f"{name}: reused record differs from its planned entry / part sizes / sha256")
            self._f.flush()
            self.reuse.copy(name, self._f.fileno(), self.base, self.offs[name], sha)
            self._put.add(name)
            return name
        name, e, parts = encode_record(rec, self.names)
        self._check_put(name)
        if e != self.entries[name] or {p: parts[p].nbytes for p in parts} != self.sizes[name]:
            raise HxFormatError(f"{name}: record differs from its planned entry / part sizes")
        h = hashlib.sha256()
        for p in sorted(parts):
            b = memoryview(parts[p])
            h.update(b)
            self._f.seek(self.base + self.offs[name][p])
            self._f.write(b)
        if h.hexdigest() != self.hashes[name]:
            raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
        self._put.add(name)
        return name

    def put_done(self, name: str) -> str:
        """put() of a record written elsewhere (WritePool: its parts checked and written by a pool process)."""
        self._check_put(name)
        self._put.add(name)
        return name

    def finish(self) -> dict:
        """Every planned record put -> the file sized, synced, its header re-read and checked, renamed to <path>."""
        self._require(_DirectPhase.WRITING, "finish")
        missing = sorted(set(self.entries) - self._put)
        if missing:
            raise HxFormatError(f"{len(missing)} planned tensor(s) never put, e.g. {missing[:3]}")
        self._f.truncate(self.total)   # the alignment gaps and the tail read as zero bytes
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        self._f = None
        if self.tmp.stat().st_size != self.total:
            self._phase = _DirectPhase.ABORTED
            raise HxFormatError(f"{self.tmp}: {self.tmp.stat().st_size} bytes, expected {self.total}")
        with open(self.tmp, "rb") as f:
            if f.read(len(self.header)) != self.header:
                self._phase = _DirectPhase.ABORTED
                raise HxFormatError(f"{self.tmp}: header bytes differ from the laid-out header")
        os.replace(self.tmp, self.path)
        self._phase = _DirectPhase.FINISHED
        return dict(path=str(self.path), file_bytes=self.total, signature=self.signature)

    def abort(self):
        """Closes the file (idempotent); the .partial stays (never mistaken for the model: only <path> is read)."""
        if self._f is not None and not self._f.closed:
            self._f.close()
        self._f = None
        if self._phase in (_DirectPhase.PLANNING, _DirectPhase.WRITING):
            self._phase = _DirectPhase.ABORTED


# ------------------------------------------------------------------------------------------------ pooled write
def _resolve_file_parts(recs: list, base_dir: Path) -> list:
    for rec in recs:
        if isinstance(rec, PrepackedRecord):
            for p, v in list(rec.parts.items()):
                if isinstance(v, FilePart) and not Path(v.path).is_absolute():
                    rec.parts[p] = FilePart(str(base_dir / v.path), v.nbytes)
    return recs


def load_source(path) -> list:
    """The records of a work-directory file: a layer / MTP file ({'records': [...], ...}) or a table part (one
    record). Relative ``FilePart`` paths are resolved against ``Path(path).parent``."""
    d = torch.load(path, weights_only=False)
    recs = d["records"] if isinstance(d, dict) else [d]
    return _resolve_file_parts(recs, Path(path).parent)


def _try_plan_sidecar(path, names: Names) -> tuple[list, list] | None:
    """Read metadata-only ``<path>.plan.json`` when present and fresh (exact ``st_size`` + ``st_mtime_ns`` + ``names``).
    Returns ``([(name, entry, sizes, sha256)], [record_name])`` without touching payload bytes, or ``None`` if absent/stale."""
    sc_p = plan_sidecar_path(path)
    if not sc_p.is_file():
        return None
    try:
        sc = json.loads(sc_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise HxFormatError(f"{sc_p}: unreadable plan sidecar: {e}") from None
    if not isinstance(sc, dict) or sc.get("format") != PLAN_SIDECAR_FORMAT:
        raise HxFormatError(f"{sc_p}: unexpected plan sidecar format {sc.get('format') if isinstance(sc, dict) else None!r}")
    if sc.get("names") != names.meta():
        return None
    src = Path(path)
    if not src.is_file():
        return None
    st = src.stat()
    if int(st.st_size) != sc.get("source_size") or int(st.st_mtime_ns) != sc.get("source_mtime_ns"):
        return None
    recs = sc.get("records")
    if not isinstance(recs, list):
        raise HxFormatError(f"{sc_p}: plan sidecar missing records list")
    out, attr = [], []
    for r in recs:
        if not isinstance(r, dict):
            raise HxFormatError(f"{sc_p}: malformed record entry in plan sidecar")
        name, e, sizes, sha = r.get("name"), r.get("entry"), r.get("sizes"), r.get("sha256")
        if not isinstance(name, str) or not isinstance(e, dict) or not isinstance(sizes, dict):
            raise HxFormatError(f"{sc_p}: malformed record metadata for {name!r}")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise HxFormatError(f"{sc_p}: invalid sha256 for {name!r}: {sha!r}")
        if part_sizes(e) != sizes:
            raise HxFormatError(f"{sc_p}: {name}: part sizes {sizes} != format-rule sizes {part_sizes(e)}")
        out.append((name, e, sizes, sha))
        attr.append(r.get("record_name"))
    return out, attr


def _plan_source(path, tm: dict, names: Names, reuse=None) -> tuple[list, list]:
    """([(name, entry, part sizes, sha256)] of a file source's records in file order, [record .name attributes]).
    tm['load'] = seconds of the load. Uses metadata-only ``<path>.plan.json`` when present and fresh (0 payload
    reads, 0 bit-packing, 0 SHA-256), or ``PrepackedRecord`` metadata directly (0 bit-packing, 0 SHA-256)."""
    if reuse is None:
        t0 = time.time()
        sc = _try_plan_sidecar(path, names)
        if sc is not None:
            tm["load"] = time.time() - t0
            tm["plan_meta_only"] = True
            return sc
    from fitq.convert.reuse import load as reuse_load
    ri = reuse_load(reuse)
    t0 = time.time()
    recs = load_source(path)
    tm["load"] = time.time() - t0
    out, attr = [], []
    for rec in recs:
        if isinstance(rec, PrepackedRecord):
            sizes = _check_prepacked_meta(rec, names)
            out.append((rec.name, dict(rec.entry), sizes, rec.sha256))
            attr.append(rec.record_name)
            tm["prepacked"] = tm.get("prepacked", 0) + 1
            continue
        hit = _reuse_hit(ri, rec, names)
        if hit is not None:
            out.append((hit[0], *hit[1][:3]))
            tm["reused"] = tm.get("reused", 0) + 1
        else:
            name, e, parts = encode_record(rec, names)
            out.append((name, e, {p: parts[p].nbytes for p in parts}, _parts_sha256(parts)))
        attr.append(getattr(rec, "name", None))
    return out, attr


def _pwrite_all(fd: int, b: memoryview, off: int):
    while len(b):
        n = os.pwrite(fd, b, off)
        b, off = b[n:], off + n


def _unlink_source_with_sidecars(path, extra_paths=()) -> None:
    """Remove a finished work-directory source file, its metadata sidecars, and exact caller-owned sidecar paths."""
    src = Path(path)
    targets = [src, plan_sidecar_path(src), Path(str(src) + ".meta.json"), *(Path(p) for p in extra_paths)]
    for p in targets:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _put_source(path, tmp: str, base: int, planned: dict, tm: dict, names: Names, reuse=None,
                verify_prepacked: bool = True, delete_after: bool = False) -> list:
    """DirectWriter.put() of a file source's records on this process's own handle of <path>.partial. planned: {name:
    (entry, part sizes, sha256, {part: offset in the data region})} of exactly this source's records. PrepackedRecords
    stream directly to ``tmp`` with ZERO bit-packing (and single streaming SHA-256 verification when
    ``verify_prepacked`` is True)."""
    from fitq.convert.reuse import load as reuse_load
    ri = reuse_load(reuse)
    done = set()
    t0 = time.time()
    recs = load_source(path)
    tm["load"] = time.time() - t0
    with open(tmp, "r+b") as f:
        fd = f.fileno()
        for rec in recs:
            if isinstance(rec, PrepackedRecord):
                sizes = _check_prepacked_meta(rec, names)
                name = rec.name
                if name not in planned or name in done:
                    raise HxFormatError(
                        f"tensor {name!r} {'not planned in this source' if name not in planned else 'put twice'}"
                    )
                pe, ps, sha, offs = planned[name]
                if rec.entry != pe or sizes != ps or rec.sha256 != sha:
                    raise HxFormatError(f"{name}: prepacked record differs from its planned entry / part sizes / sha256")
                h = hashlib.sha256() if verify_prepacked else None
                for p in sorted(rec.parts):
                    pos = [base + offs[p]]

                    def _write_at(mv, _pos=pos):
                        _pwrite_all(fd, mv, _pos[0])
                        _pos[0] += len(mv)

                    _stream_part(rec.parts[p], _write_at, h)
                if h is not None and h.hexdigest() != sha:
                    raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
                tm["prepacked"] = tm.get("prepacked", 0) + 1
                done.add(name)
                continue
            hit = _reuse_hit(ri, rec, names)
            name = hit[0] if hit is not None else None
            if hit is None:
                name, e, parts = encode_record(rec, names)
            if name not in planned or name in done:
                raise HxFormatError(f"tensor {name!r} {'not planned in this source' if name not in planned else 'put twice'}")
            pe, ps, sha, offs = planned[name]
            if hit is not None:
                if hit[1][:3] != (pe, ps, sha):
                    raise HxFormatError(f"{name}: reused record differs from its planned entry / part sizes / sha256")
                ri.copy(name, fd, base, offs, sha)
                tm["reused"] = tm.get("reused", 0) + 1
                done.add(name)
                continue
            if e != pe or {p: parts[p].nbytes for p in parts} != ps:
                raise HxFormatError(f"{name}: record differs from its planned entry / part sizes")
            h = hashlib.sha256()
            for p in sorted(parts):
                b = memoryview(parts[p]).cast("B")
                h.update(b)
                _pwrite_all(fd, b, base + offs[p])
            if h.hexdigest() != sha:
                raise HxFormatError(f"{name}: bytes differ from the planned sha256 (non-deterministic record source)")
            done.add(name)
    missing = sorted(set(planned) - done)
    if missing:
        raise HxFormatError(f"{len(missing)} planned tensor(s) not in the source at put, e.g. {missing[:3]}")
    if delete_after:
        owned_bins = [
            Path(v.path)
            for rec in recs if isinstance(rec, PrepackedRecord)
            for v in rec.parts.values() if isinstance(v, FilePart)
        ]
        _unlink_source_with_sidecars(path, extra_paths=owned_bins)
    return sorted(done)


# what encode_record runs threaded: the torch elementwise / reduction ops of check_and_pack_rings (states_from_symbols:
# roll, or, compare, any; symbols_to_words: shift, and, sum; the int32 -> int64 widening) and _as_bytes' copies, i.e.
# ATen's intra-op pool (OpenMP). numpy (astype, packbits), hashlib and torch.load run on one thread. The OpenMP
# runtime reads its thread count when it starts (at the torch import of a spawned process, before any initializer),
# so a pool process gets these variables set to its thread count in its environment at spawn time.
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")


@contextlib.contextmanager
def _thread_env(threads: int):
    """os.environ's thread-count variables = threads while processes are spawned; the parent's restored after."""
    old = {k: os.environ.get(k) for k in _THREAD_ENV}
    os.environ.update({k: str(threads) for k in _THREAD_ENV})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _os_threads() -> int | None:
    """OS threads of this process (Linux /proc; None elsewhere)."""
    try:
        return len(os.listdir("/proc/self/task"))
    except OSError:
        return None


def _codes_snapshot() -> str:
    from fitq.format.codes import SNAPSHOT
    return SNAPSHOT


_POOL: dict = {}   # a pool process's shared claim counter and stop flag (set by _pool_init)


def _pool_init(counter, stop, threads: int, snapshot: str = "0.1"):
    from fitq.format.codes import set_snapshot
    set_snapshot(snapshot)   # the parent's FITQ snapshot (a spawned process starts at 0.1): its records' codes
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:   # already set / inter-op work started (encode_record does not use the inter-op pool)
        pass
    _POOL.update(counter=counter, stop=stop)


def _drain(job: str, sources: list, arg, counter=None, stop=None) -> dict:
    """Claims file sources (shared counter) until none is left or another process failed; {'res': {source index:
    result}, 'stats': [per source: pid, wall / cpu / load seconds, torch and OS threads]}. Runs in every pool process
    and in the main process."""
    counter = counter if counter is not None else _POOL["counter"]
    stop = stop if stop is not None else _POOL["stop"]
    out, stats = {}, []
    while True:
        with counter.get_lock():
            if stop.value or counter.value >= len(sources):
                return {"res": out, "stats": stats}
            i = counter.value
            counter.value += 1
        tm: dict = {}
        t0, c0 = time.time(), time.process_time()
        try:
            out[i] = (
                _plan_source(sources[i], tm, arg[0], arg[1])
                if job == "plan"
                else _put_source(
                    sources[i], *arg[:2], arg[2][i], tm, arg[3], arg[4],
                    verify_prepacked=(arg[5] if len(arg) > 5 else True),
                    delete_after=(i in arg[6] if len(arg) > 6 else False),
                )
            )
        except BaseException as e:
            stop.value = 1
            raise HxFormatError(f"write pool ({job}, pid {os.getpid()}): {sources[i]}: {type(e).__name__}: {e}") \
                from None
        stats.append(dict(source=i, pid=os.getpid(), wall=time.time() - t0, cpu=time.process_time() - c0,
                          load=tm.get("load"), reused=tm.get("reused", 0), prepacked=tm.get("prepacked", 0),
                          meta_only=bool(tm.get("plan_meta_only", False)), torch_threads=torch.get_num_threads(),
                          os_threads=_os_threads(), omp=os.environ.get("OMP_NUM_THREADS")))


class _PoolPhase(str, Enum):
    INIT = "init"
    PLANNED = "planned"
    PUT_DONE = "put_done"
    CLOSED = "closed"


class WritePool:
    """DirectWriter's two passes over N processes (convert --write-procs N > 1) with T threads each (--write-threads);
    the same file as the serial passes. procs 1: no pool process (this process takes every file source; tests).
    Records come from FILE SOURCES (work-directory files: layer / MTP files, table parts), each loaded, encoded and
    put by one process (procs - 1 pool processes and this one claim them in turn: at most `procs` files in memory),
    and the MAIN SOURCE: main(names), records of this process (planned and put through the DirectWriter); names() ->
    the set of the file sources' record .name attributes (this process first works off the remaining file sources),
    so main records may depend on them. main must give the same records on both passes. Pool processes are spawned
    with OMP / MKL / OPENBLAS_NUM_THREADS = threads in their environment (the parent's restored), then
    torch.set_num_threads(threads), torch.set_num_interop_threads(1); this process runs torch.set_num_threads(threads)
    during plan() / put(): procs x threads threads in all. stats[job]: per source, which process, wall / cpu / load
    seconds, threads. Every planned tuple goes through DirectWriter.plan_planned (plan()'s duplicate checks), every
    put name through put_done; begin() and finish() are the caller's, unchanged. A failed process stops the others and
    raises HxFormatError with its message (the .partial stays, never <path>)."""

    def __init__(self, w: DirectWriter, sources: list, procs: int, threads: int = 1):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        if procs < 1 or threads < 1:
            raise HxFormatError(f"WritePool: procs {procs}, threads {threads}: each at least 1")
        self.w, self.sources, self.threads = w, [str(s) for s in sources], threads
        ctx = mp.get_context("spawn")
        self.counter, self.stop = ctx.Value("q", 0), ctx.Value("b", 0)
        self.nw = min(procs - 1, len(self.sources))
        with _thread_env(threads):
            self.ex = (ProcessPoolExecutor(self.nw, mp_context=ctx, initializer=_pool_init,
                                           initargs=(self.counter, self.stop, threads, _codes_snapshot()))
                       if self.nw else None)
        self.names: set | None = None    # the file sources' record .name attributes (after plan)
        self.src: dict = {}              # source index -> its record names (after plan)
        self.futs: list = []             # the pool processes' _drain futures of the running pass
        self.stats: dict = {}            # 'plan' / 'put' -> [per-source stats of _drain]
        self._phase = _PoolPhase.INIT

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        self.close(abort=et is not None)

    def close(self, abort: bool = False):
        self._phase = _PoolPhase.CLOSED
        if self.ex is None:
            return
        if abort:
            self.stop.value = 1
            for p in list((getattr(self.ex, "_processes", None) or {}).values()):
                p.terminate()
        self.ex.shutdown(wait=True, cancel_futures=True)
        self.ex = None

    def _run(self, job: str, main, arg):
        """Starts the pool on the file sources, runs main(names) here, joins; {source index: result}."""
        from concurrent.futures import FIRST_EXCEPTION, wait
        from concurrent.futures.process import BrokenProcessPool
        self.counter.value, self.stop.value = 0, 0
        with _thread_env(self.threads):   # the executor spawns its processes on submit
            futs = self.futs = ([self.ex.submit(_drain, job, self.sources, arg) for _ in range(self.nw)]
                                if self.ex else [])
        res: dict = {}

        def names():
            if "joined" not in res:
                mine = _drain(job, self.sources, arg, self.counter, self.stop)
                wait(futs, return_when=FIRST_EXCEPTION)
                for f in futs:
                    if f.done() and f.exception() is not None:
                        self.stop.value = 1
                        e = f.exception()
                        if isinstance(e, BrokenProcessPool):
                            raise HxFormatError(f"write pool ({job}): a pool process died (killed / out of memory?): "
                                                f"{e}") from None
                        raise e
                for f in futs:
                    got = f.result()
                    mine["res"].update(got["res"])
                    mine["stats"] += got["stats"]
                if sorted(mine["res"]) != list(range(len(self.sources))):
                    raise HxFormatError(f"write pool ({job}): sources "
                                        f"{sorted(set(range(len(self.sources))) - set(mine['res']))} not done")
                res["joined"] = mine["res"]
                self.stats[job] = sorted(mine["stats"], key=lambda s: s["source"])
            return self.names if job == "put" else {n for i in res["joined"] for n in res["joined"][i][1]}

        old = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        try:
            for r in main(names):
                (self.w.plan if job == "plan" else self.w.put)(r)
            names()
        except BaseException:
            self.stop.value = 1
            raise
        finally:
            torch.set_num_threads(old)
        return res["joined"]

    def plan(self, main) -> int:
        """Pass 1: every record planned into the DirectWriter (before its begin()); returns the record count."""
        if self._phase != _PoolPhase.INIT:
            raise HxFormatError(f"WritePool.plan() in phase {self._phase.value!r} (expected 'init')")
        got = self._run("plan", main, (self.w.names, self.w.reuse_path))
        for i in range(len(self.sources)):
            self.src[i] = [self.w.plan_planned(*t) for t in got[i][0]]
        self.names = {n for i in got for n in got[i][1]}
        self._phase = _PoolPhase.PLANNED
        return len(self.w.entries)

    def put(self, main, *, delete_sources=False):
        """Pass 2 (after the DirectWriter's begin(), before its finish()): every record written at its offset.
        When ``delete_sources`` is True or a collection of source paths, each matching source file (and its
        metadata sidecars) is removed immediately after its payload bytes have been written and verified."""
        if self._phase != _PoolPhase.PLANNED:
            raise HxFormatError(f"WritePool.put() in phase {self._phase.value!r} (expected 'planned')")
        w = self.w
        if self.names is None or w._phase != _DirectPhase.WRITING:
            raise HxFormatError("WritePool.put() before plan() and the DirectWriter's begin()")
        w._f.flush()
        plans = {i: {n: (w.entries[n], w.sizes[n], w.hashes[n], w.offs[n]) for n in self.src[i]} for i in self.src}
        if delete_sources is True:
            del_indices: frozenset[int] = frozenset(range(len(self.sources)))
        elif delete_sources:
            del_paths = {str(Path(p).resolve()) for p in delete_sources}
            del_indices = frozenset(
                i for i, s in enumerate(self.sources) if str(Path(s).resolve()) in del_paths
            )
        else:
            del_indices = frozenset()
        got = self._run(
            "put", main, (str(w.tmp), w.base, plans, w.names, w.reuse_path, w.verify_prepacked, del_indices)
        )
        for i in range(len(self.sources)):
            if sorted(got[i]) != sorted(self.src[i]):
                raise HxFormatError(f"write pool: {self.sources[i]}: put {len(got[i])} records, planned "
                                    f"{len(self.src[i])}")
            for n in got[i]:
                w.put_done(n)
        self._phase = _PoolPhase.PUT_DONE

    def summary(self, job: str) -> str:
        """One line of a pass's stats per process: sources, wall, cpu / wall (threads actually busy), load seconds,
        torch and OS threads."""
        per: dict = {}
        for s in self.stats.get(job, []):
            p = per.setdefault(s["pid"], dict(n=0, wall=0.0, cpu=0.0, load=0.0, tt=s["torch_threads"],
                                              ot=s["os_threads"], omp=s["omp"]))
            p["n"] += 1
            p["wall"] += s["wall"]
            p["cpu"] += s["cpu"]
            p["load"] += s["load"] or 0.0
        return f"{job}: " + "; ".join(
            f"pid {pid}{' (main)' if pid == os.getpid() else ''}: {p['n']} sources {p['wall']:.0f}s cpu/wall "
            f"{p['cpu'] / max(p['wall'], 1e-9):.2f} load {p['load']:.0f}s torch_threads {p['tt']} os_threads {p['ot']} "
            f"OMP_NUM_THREADS {p['omp']}"
            for pid, p in sorted(per.items()))


def write(path, records: list, meta: dict, spool_dir=None) -> dict:
    """Convenience wrapper: Writer(path, spool_dir or the output directory, the names of meta), add every record,
    close(meta)."""
    w = Writer(path, spool_dir if spool_dir is not None else Path(path).resolve().parent, Names.of_meta(meta))
    try:
        for r in records:
            w.add(r)
        return w.close(meta)
    finally:
        w.abort()


FitqWriter = DirectWriter
