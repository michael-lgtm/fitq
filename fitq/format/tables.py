# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Lookup tables stored row by row (SPEC §5.3 int8row, §5.6 packedrow): the record,
the encoders and the pure-torch CPU decoders. No rotation; one fp16 scale per row.

  int8row     u8 [R, d] (0..255, unified with plain8), q = u - 128; converter rule: scale = fp16(absmax / 127),
              q = RNE(x / scale) clamped to [-127, 127]
  int6row     legacy pre-1.0 6-bit rows (retired from FITQ 1.0)
  packedrow   rows in any FITQ 1.0 trellis code type (t2..t6), row width d a positive multiple of 32. Each row of d
              values is cut into floor(d / 256) pieces of 256 values (256 / V steps, the code's W words) plus a tail
              ring of r = d mod 256 values (r / V steps in ceil(r kS / (32 V)) words; unused monolithic or coarse pad
              bits are zero, and fine pad bits are always zero since d % 32 == 0); each piece is its own tail-biting
              stream (SPEC §6.1), step t holds values V t .. V t + V - 1 of the piece, step phase = t; scale =
              fp16(row RMS) as the packed codes; states come from the code's tail-biting encoder (CUDA). Value as the
              packed code (SPEC §6.7) with s_row := scale.
Value of int8row / int6row: fp32(scale) * fp32(u - centre) (centre 128 / 32).
Rows whose scale underflows fp16 to 0 (row absmax below ~3.8e-6 for int8row: all-zero or near-zero rows) get
scale = 2^-14 (SCALE_FLOOR, the smallest normal fp16): their q are 0 (int8row decodes them to exactly 0) and the
format's rule (scale finite, non-zero) holds. An overflowing scale stays a hard error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

TABLE_KINDS = ("int8row", "int6row", "packed4row", "packedrow")
PACKED_ROW_KINDS = ("packed4row", "packedrow")   # tables in a packed code type (SPEC §5.7, §5.9)
PIECE = 256
SCALE_FLOOR = 2.0 ** -14     # smallest normal fp16: the scale of a row whose scale underflowed to 0


@dataclass
class TableRowsTensor:
    """A table stored row by row. data: int8row u8 [R, d] (0..255); int6row u8 [R, d] holding u6 values (0..63);
    packedrow int64 states [R, d / V] (pieces in row order, each piece's steps in order). scale fp16 [R].
    code: packedrow only, CodeChoice.describe() of the code."""
    name: str
    kind: str
    shape: tuple
    scale: torch.Tensor
    data: torch.Tensor
    code: dict | None = None
    role: str = "embedding"
    stats: dict = field(default_factory=dict)


def pieces(d: int) -> tuple[int, int]:
    """(number of full 256-value pieces, tail ring length r) of a row of d values."""
    if d <= 0 or d % 16:
        raise ValueError(f"table row length d = {d}: must be a positive multiple of 16")
    return d // PIECE, d % PIECE


def rows_refusal(d: int, choice) -> str | None:
    """why a table / embedding of row length d cannot be stored as `choice` (int8row / int6row or a
    CodeChoice), or None: int8row takes any d > 0; legacy int6row takes d a multiple of 16; FITQ 1.0 packedrow
    requires d a positive multiple of 32 (SPEC §5.6)."""
    if choice == "int8row":
        return None if d > 0 else f"row length d = {d}: int8row needs d > 0"
    if choice == "int6row":
        return None if d > 0 and d % 16 == 0 else f"row length d = {d}: int6row needs a positive multiple of 16"
    if d <= 0 or d % 32:
        return f"row length d = {d}: {getattr(choice, 'name', choice)} packedrow needs a positive multiple of 32 (SPEC §5.6)"
    r = d % PIECE
    if not r:
        return None
    V = choice.V
    if (r // V // 2) % choice.phases:
        return (f"{choice.name} cannot encode a tail ring of {r} values ({r // V} steps): half a ring must keep the "
                f"step phase (period {choice.phases}), so d mod 256 must be a multiple of {2 * V * choice.phases}")
    return None


def packed_row_kind(bits=None) -> str:
    """the FITQ 1.0 table kind for rows in any trellis code type (t2..t6): always 'packedrow' (SPEC §5.6)."""
    return "packedrow"


def row_words(d: int, V: int, kS: int) -> int:
    """u32 words of one packed4row / packedrow row: the full pieces' words, then ceil(tail bits / 32)."""
    nf, r = pieces(d)
    return nf * (PIECE // V) * kS // 32 + -(-(r // V) * kS // 32)


def _floor_scale(s: torch.Tensor) -> torch.Tensor:
    """s with every 0 (fp16 underflow of a near-zero or all-zero row) replaced by SCALE_FLOOR"""
    import torch
    return torch.where(s == 0, torch.full_like(s, SCALE_FLOOR), s)


def _check_scale(name: str, s: torch.Tensor):
    import torch
    bad = ~torch.isfinite(s) | (s <= 0)
    if bool(bad.any()):
        r = bad.flatten().nonzero().flatten()[:8].tolist()
        raise ValueError(f"{name}: row scale not representable in fp16 (zero or overflow) for {int(bad.sum())} "
                         f"row(s), first rows {r} (all-zero or huge rows)")


# ------------------------------------------------------------------------------------------------ encoders
def int8_rows(name: str, E: torch.Tensor, role: str = "embedding", *, need_record: bool = True):
    """(optional record, reconstruction fp32 [R, d]) of a table in int8 rows."""
    import torch
    from fitq.convert.quantizers import fp16_round
    with torch.no_grad():
        Ef = E.float()
        s = _floor_scale(fp16_round(Ef.abs().amax(1, keepdim=True) / 127))
        _check_scale(name, s)
        q = torch.round(Ef / s).clamp(-127, 127) + 0.0      # + 0.0: -0 -> +0, the reader's fp32(u - 128) (bit-identical)
        rec = (
            TableRowsTensor(name, "int8row", tuple(E.shape), s.view(-1).to(torch.float16).cpu(),
                            (q + 128).to(torch.uint8).cpu(), role=role)
            if need_record
            else None
        )
        return rec, s * q


def int6_rows(name: str, E: torch.Tensor, role: str = "embedding"):
    """(record, reconstruction fp32 [R, d]) of a table in int6 rows."""
    import torch
    from fitq.convert.quantizers import fp16_round
    with torch.no_grad():
        pieces(E.shape[1])
        Ef = E.float()
        s = _floor_scale(fp16_round(Ef.abs().amax(1, keepdim=True) / 31))
        _check_scale(name, s)
        q = torch.round(Ef / s).clamp(-32, 31) + 0.0        # + 0.0: -0 -> +0, the reader's fp32(u - 32)
        rec = TableRowsTensor(name, "int6row", tuple(E.shape), s.view(-1).to(torch.float16).cpu(),
                              (q + 32).to(torch.uint8).cpu(), role=role)
        return rec, s * q


def packed_rows(name: str, E: torch.Tensor, code: str | None = None, effort: str | None = None,
                end: str | None = None, role: str = "embedding", device="cuda", kernel: str = "auto", choice=None,
                need_recon: bool = True):
    """(record, the encoder's reconstruction fp32 [R, d] on `device`, or None when need_recon=False) of a table in a
    packed code type: packed4row for a 4-bit code type, packedrow for any other. The tail-biting search runs on CUDA
    (the code's own encoder); fp16 RMS row scale as the packed codes. Rows always re-run a sequence the fast kernel
    truncated under ties on the reference search (pmvit.TRUNC_RERUN = pm_viterbi while they encode, whatever
    --trunc-rerun says): all-zero rows (scale floored, every target 0) and constant rows are exact ties for the fast
    kernel, and real tables have them, so without it a conversion would stop at its very end. The reference gives the
    fast kernel's states wherever it does not truncate, so the result does not depend on the switch; the re-runs are
    counted (pmvit.COUNTS, the parts' .enc.json, meta.trunc_reruns). code None: the process's 4-bit code
    (codes.default_code(4), i.e. t4 in FITQ 1.0). choice: a CodeChoice to use as it is (the run's --embedding /
    --table choice; code / effort / end / kernel then unused)."""
    import torch
    from fitq.convert.quantizers import fp16_round
    from fitq.convert.runtime.clock import packing_timer
    from fitq.format.codes import CodeChoice, default_code
    from fitq.convert.enc import pmvit
    with torch.no_grad():
        cc = choice if choice is not None else CodeChoice(code or default_code(4), effort, end, kernel)
        R, d = E.shape
        bad = rows_refusal(d, cc)
        if bad:
            raise ValueError(f"{name}: {bad}")
        nf, r = pieces(d)
        V = cc.V
        Ef = E.float().to(device)
        s = _floor_scale(fp16_round(Ef.pow(2).mean(1, keepdim=True).sqrt()))
        _check_scale(name, s)
        X = Ef / s
        enc = cc.pm
        states = torch.empty(R, d // V, dtype=torch.int64)
        vals = torch.empty(R, d // V, V, dtype=torch.float32, device=Ef.device) if need_recon else None
        segs = [(i * PIECE, PIECE) for i in range(nf)] + ([(nf * PIECE, r)] if r else [])
        rerun0, pmvit.TRUNC_RERUN = pmvit.TRUNC_RERUN, "pm_viterbi"
        try:
            for a, n in segs:
                Xs = X[:, a:a + n].reshape(R, n // V, V)
                bs = max(1, (2 << 30) // enc.bp_bytes_per_seq(n // V))
                for b in range(0, R, bs):
                    with packing_timer(Ef.device):   # the conversion clock's 'packing' phase
                        st = enc.encode(Xs[b:b + bs].contiguous(), True)
                    states[b:b + bs, a // V:(a + n) // V] = st.cpu()
                    if vals is not None:
                        vals[b:b + bs, a // V:(a + n) // V] = enc.decode(st)[..., :V]
        finally:
            pmvit.TRUNC_RERUN = rerun0
        rec = TableRowsTensor(name, packed_row_kind(cc.bits_per_weight), (R, d), s.view(-1).to(torch.float16).cpu(),
                              states, code=cc.describe(), role=role)
        return rec, (vals.reshape(R, d) * s if vals is not None else None)


def encode_table_streamed(
    name: str,
    shape: tuple[int, int],
    read_rows,
    choice,
    *,
    role: str = "table",
    device="cuda",
    chunk_rows: int | None = None,
) -> TableRowsTensor:
    """Encode a 2-D host-side table in bounded row chunks (bit-exact with full-tensor encoding, <=32 MiB peak VRAM).

    ``read_rows(r0, r1)`` returns a CPU ``torch.Tensor`` of shape ``[r1 - r0, d]``.
    """
    import torch
    from fitq.format.codes import CodeChoice

    R, d = int(shape[0]), int(shape[1])
    if chunk_rows is None:
        # Target <= 32 MiB fp32 per chunk, rounded to a multiple of 128 for 2D FP8 block-aligned slicing
        raw_rows = max(128, min(65536, (32 << 20) // max(1, d * 4)))
        chunk_rows = max(128, (raw_rows // 128) * 128)

    scales = torch.empty(R, dtype=torch.float16)
    if isinstance(choice, CodeChoice):
        bad = rows_refusal(d, choice)
        if bad:
            raise ValueError(f"{name}: {bad}")
        kind = packed_row_kind(choice.bits_per_weight)
        data = torch.empty(R, d // choice.V, dtype=torch.int64)
        code_desc = choice.describe()
    elif choice in ("int8row", "int6row"):
        if choice == "int6row":
            pieces(d)
        kind = choice
        data = torch.empty(R, d, dtype=torch.uint8)
        code_desc = None
    else:
        raise ValueError(f"{name}: unsupported table encoding choice {choice!r}")

    with torch.no_grad():
        for r0 in range(0, R, chunk_rows):
            r1 = min(R, r0 + chunk_rows)
            chunk = read_rows(r0, r1)
            if isinstance(choice, CodeChoice):
                sub, _ = packed_rows(name, chunk, role=role, device=device, choice=choice, need_recon=False)
            else:
                sub, _ = (int8_rows if choice == "int8row" else int6_rows)(name, chunk.to(device), role=role)
            scales[r0:r1].copy_(sub.scale)
            data[r0:r1].copy_(sub.data)
            del chunk, sub
    return TableRowsTensor(name, kind, (R, d), scales, data, code=code_desc, role=role)


def table_wire_spec(
    name: str,
    shape: tuple[int, int],
    choice,
    names,
    *,
    role: str = "table",
) -> tuple[dict, str, int, int]:
    """Return ``(header_entry, data_part_key, scale_total_bytes, data_total_bytes)`` for a 2-D table."""
    from fitq.format.codes import CodeChoice
    from fitq.format.header import _code_fields

    R, d = int(shape[0]), int(shape[1])
    if R <= 0 or d <= 0:
        raise ValueError(f"{name}: table shape ({R}, {d}) must be positive")
    if isinstance(choice, CodeChoice):
        bad = rows_refusal(d, choice)
        if bad:
            raise ValueError(f"{name}: {bad}")
        kind = packed_row_kind(choice.bits_per_weight)
        cc, ce = _code_fields(name, choice.describe())
        entry = dict(kind=kind, shape=[R, d], layer=names.layer_of(name), role=role, **ce)
        return entry, "streams", R * 2, R * 4 * row_words(d, cc.V, cc.kS)
    if choice == "int8row":
        entry = dict(kind="int8row", shape=[R, d], layer=names.layer_of(name), role=role)
        return entry, "u8", R * 2, R * d
    if choice == "int6row":
        pieces(d)
        entry = dict(kind="int6row", shape=[R, d], layer=names.layer_of(name), role=role)
        return entry, "u6", R * 2, R * (d // 16) * 12
    raise ValueError(f"{name}: unsupported table encoding choice {choice!r}")


def encode_table_range_to_pwrite(
    name: str,
    shape: tuple[int, int],
    r0: int,
    r1: int,
    read_rows,
    choice,
    scale_path,
    data_path,
    names,
    *,
    role: str = "table",
    device="cuda",
    chunk_rows: int | None = None,
) -> tuple[int, int]:
    """Encode row range ``[r0, r1)`` of a 2-D table directly into disjoint ``os.pwrite`` byte ranges of
    pre-sized ``scale_path`` and ``data_path`` files (constant host RAM, bit-exact with ``_encode_table``)."""
    import os
    import torch
    from fitq.format.codes import CodeChoice
    from fitq.format.writer import _encode_table, _pwrite_all

    R, d = int(shape[0]), int(shape[1])
    r0, r1 = int(r0), int(r1)
    if r0 < 0 or r1 < r0 or r1 > R:
        raise ValueError(f"{name}: invalid row range [{r0}, {r1}) for R={R}")
    _entry, data_key, _scale_total, data_total = table_wire_spec(name, (R, d), choice, names, role=role)
    row_data_bytes = data_total // R
    if chunk_rows is None:
        raw_rows = max(128, min(65536, (32 << 20) // max(1, d * 4)))
        chunk_rows = max(128, (raw_rows // 128) * 128)

    scale_fd = os.open(os.fspath(scale_path), os.O_RDWR)
    data_fd = -1
    try:
        data_fd = os.open(os.fspath(data_path), os.O_RDWR)
        with torch.no_grad():
            for s0 in range(r0, r1, chunk_rows):
                s1 = min(r1, s0 + chunk_rows)
                chunk = read_rows(s0, s1)
                if isinstance(choice, CodeChoice):
                    sub, _ = packed_rows(name, chunk, role=role, device=device, choice=choice, need_recon=False)
                else:
                    sub, _ = (int8_rows if choice == "int8row" else int6_rows)(name, chunk.to(device), role=role)
                _n, _e, sub_parts = _encode_table(sub, names)
                scale_mv = memoryview(sub_parts["scale"]).cast("B")
                data_mv = memoryview(sub_parts[data_key]).cast("B")
                want_s, want_d = (s1 - s0) * 2, (s1 - s0) * row_data_bytes
                if len(scale_mv) != want_s or len(data_mv) != want_d:
                    raise ValueError(
                        f"{name}: rows [{s0}, {s1}) packed to ({len(scale_mv)}, {len(data_mv)}) bytes, "
                        f"expected ({want_s}, {want_d})"
                    )
                _pwrite_all(scale_fd, scale_mv, s0 * 2)
                _pwrite_all(data_fd, data_mv, s0 * row_data_bytes)
                del chunk, sub, sub_parts
        os.fsync(scale_fd)
        os.fsync(data_fd)
    finally:
        if data_fd >= 0:
            os.close(data_fd)
        os.close(scale_fd)
    return (r1 - r0) * 2, (r1 - r0) * row_data_bytes


def rows_values(rec: TableRowsTensor) -> torch.Tensor:
    """fp32 [R, d] values of a table record (the readers' arithmetic, SPEC §5.3 / §5.6 / §6.7; on the CPU)."""
    import torch
    s = rec.scale.float()[:, None]
    if rec.kind in ("int8row", "int6row"):
        return s * (rec.data.long() - (128 if rec.kind == "int8row" else 32)).float()
    from fitq.format.codes import choice_of_record
    cc = choice_of_record(rec.code)   # the record's setting (or its label's spec meaning), never today's table
    q = packed_row_qvalues(cc, rec.data, rec.shape[1])
    c32, u32 = torch.tensor(cc.centre, dtype=torch.float32), torch.tensor(cc.unit, dtype=torch.float32)
    return ((q.float() - c32) * u32) * s


# ------------------------------------------------------------------------------------------------ int6 bytes
def pack_u6(u: torch.Tensor) -> torch.Tensor:
    """u6 values uint8 [R, d] -> bytes uint8 [R, d / 16 * 12]."""
    import torch
    R, d = u.shape
    g = u.reshape(R, d // 16, 16).long()
    lo = g[..., :12].reshape(R, d // 16, 3, 4)
    hi = g[..., 12:]                                                    # [R, G, 4] (e)
    sh = torch.tensor([0, 2, 4]).view(1, 1, 3, 1)
    b = lo | (((hi[:, :, None, :] >> sh) & 3) << 6)
    return b.reshape(R, d // 16 * 12).to(torch.uint8)


def unpack_u6(b: torch.Tensor, d: int) -> torch.Tensor:
    """bytes uint8 [R, d / 16 * 12] -> u6 values uint8 [R, d]."""
    import torch
    R = b.shape[0]
    g = b.reshape(R, d // 16, 3, 4).long()
    lo = (g & 63).reshape(R, d // 16, 12)
    sh = torch.tensor([0, 2, 4]).view(1, 1, 3, 1)
    hi = (((g >> 6) & 3) << sh).sum(2)                                  # [R, G, 4]
    return torch.cat([lo, hi], -1).reshape(R, d).to(torch.uint8)


# ------------------------------------------------------------------------------------------------ CPU decoders
def piece_split(x: torch.Tensor, d: int, per_value: float):
    """Split the last dim of x (d * per_value entries per row) into (full pieces [R, nf, 256 * per_value], tail
    [R, r * per_value])."""
    nf, r = pieces(d)
    a = int(nf * PIECE * per_value)
    return x[:, :a].reshape(x.shape[0], nf, int(PIECE * per_value)), x[:, a:]


def packed_row_qvalues(cc, states: torch.Tensor, d: int) -> torch.Tensor:
    """u8 values q [R, d] (int64) of packed4row / packedrow states [R, d / V] (CodeChoice.qbytes_cpu per piece: phase
    = step index within the piece)."""
    import torch
    R = states.shape[0]
    full, tail = piece_split(states, d, 1 / cc.V)
    out = [cc.qbytes_cpu(full).reshape(R, -1)] if full.shape[1] else []
    if tail.shape[1]:
        out.append(cc.qbytes_cpu(tail).reshape(R, -1))
    return torch.cat(out, 1)
