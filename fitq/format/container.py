# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""The FITQ file (container "FITQ", version 1): writer, reader and `load()`.

Container (byte offsets from the start of the file; all integers little-endian)
  0..3     magic, ASCII "FITQ" (FORMAT_MAGIC)
  4..7     u32 container version = 1 (FORMAT_VERSION)
  8..15    u64 H = header length in bytes
  16..     H bytes: UTF-8 JSON, padded with ASCII spaces so that 16 + H is a multiple of 64; the JSON text is the
           canonical form json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
           (the reader refuses any other spelling)
  16+H..   payload; every part starts at a multiple of 64 bytes from the payload start; parts are laid out in
           tensor-name order, then part-name order (both sorted by Python str order = code point order), each at the
           first multiple of 64 at or after the end of the previous part; the gaps are zero bytes; the file ends with
           the last byte of the last part (no trailing bytes).
File extension: ".fitq" (FILE_EXT).

Header JSON (top level, exactly these keys)
  format   "FITQ"
  version  1
  meta     the converter's dict (settings, signature inputs, 'experts_per_token', 'num_experts', 'activation_route',
           ...; passed through) which MUST hold 'partial': null for a complete model, or {"layers": [l, ...]} (sorted
           distinct decoder layers) for a layer-set file whose every tensor has its layer in that list (no head,
           embedding, MTP; the writer checks this), optionally with "ends": true (rehearsal file: also every layer -1
           tensor and the n-gram table); load() refuses a layer-set file unless allow_partial=True. Every
           converter meta key is information to the reader. Plus three keys the writer owns (a converter meta holding
           them is refused; the reader verifies them):
             tensor_sha256  {tensor name: sha256 hex of that tensor's parts' bytes concatenated in part-name order}
           Legacy form (meta.snapshot absent or "0.2"):
             sizes          {tensor name: {"bytes": sum of the tensor's part byte counts, "role": the record's role}}
             signature      sha256 hex of canonical_json({"meta": meta without 'signature', "tensors": tensors})
                            (covers every tensor field, every offset and, via tensor_sha256, every payload byte)
           1.0 form (meta.snapshot "1.0"; any snapshot other than absent / 0.1 / 0.2 is read with these rules):
             no sizes (a reader refuses it), no stats (the converter writes them to the sidecar STATS_NAME, listed
             in meta.source_files);
             weights_sha256 sha256 of '{"tensor_sha256":' + T + ',"tensors":' + R + '}' (T, R = the stored JSON texts
                            of meta.tensor_sha256 and tensors; computed for every file: drafters bind to it)
             signature      sha256 of the stored header text (no padding) with the signature's 64 digits as ASCII
                            '0'; the writer refuses a text in which '"signature":"' occurs other than once
           Readers skip a record they do not know (unknown kind / code / dtype / key / part; layout and sha256 still
           checked) unless it is needed (HxFile need=); meta.snapshot never refuses anything.
           Not stored: record.stats (timings; the converter puts deterministic stats into meta itself), so identical
           inputs give a byte-identical file; 'file_bytes' (the real file size) is added by the reader to HxFile.meta.
  tensors  {tensor name: entry}. Names: the checkpoint name the record replaces (e.g.
           'model.language_model.layers.3.mlp.down_proj.weight'); routed experts
           '<layers><l>.<experts>.<e>.gate_up' / '.down' (explicit meta.names required in FITQ 1.0); sign vectors under
           their rotation key ('L<l>.in.<leader>', 'L<l>.in.<experts>.<e>.down', 'HEAD.in.lm_head').

Tensor entry: every FITQ 1.0 kind has exactly the common keys
  kind   "exact" | "int8row" | "packed" | "packedrow" | "plain8" | "signs"
         (legacy pre-1.0 kinds are refused in FITQ 1.0 headers via RETIRED_10)
  shape  list of ints
  layer  int: l for names '<layers><l>.…' and sign keys 'L<l>.…'; -1 for every other name (embedding, head
         'HEAD.in.…', final norm, vision, MTP 'mtp.…' and MTP sign keys 'MTP.…'); the writer checks it against its
         Names, the reader takes it as information (SPEC)
  role   str (the record's role)
  parts  {part name: [offset from payload start, byte count]}
plus exactly the kind's own keys and parts (6 orthogonal FITQ 1.0 storage kinds):

  packed   matrix in a FITQ 1.0 trellis code, rotated basis W~ = V W U^T [N, K] (N, K positive multiples of 16)
    keys   code (FITQ 1.0 trellis code type: t2 | t2p5 | t3 | t3p5 | t4 | t5 | t6;
           optional test codes when FITQ_TEST_CODES names them: fitq.format.codes.TEST_CODES),
           effort (the converter's effort key, e.g. "4x"; informative, any string), unit (the fp32 value used in
           decoding, written as the JSON number of that fp32; the reader checks only finite, > 0 and exactly fp32,
           and decodes with the STORED unit), centre (float), L, kS, V (ints;
           checked against the code type), rot_in, rot_out (Hadamard block sizes, powers of two dividing K resp. N;
           1 = no rotation on that side), sign_in (key of the input 'signs' entry, null iff rot_in == 1)
           The writer checks a record's unit / centre / L / kS / V against its code dict's setting
           (record_choice: the `setting` / effort_std block, else the label's spec meaning).
    parts  streams: u32 LE words; one stream per 16 x 16 tile, tiles row-major over W~ [N, K], each stream's words
                    contiguous; words per stream = (256 / V) * kS / 32; stream bit x = bit 31 - (x mod 32) of word
                    floor(x / 32) (MSB-first); step t stores its kS-bit symbol (state_t & (2^kS - 1)) at stream bits
                    [t kS, (t + 1) kS); state_t = the L-bit window of the stream ending at bit (t + 1) kS, circular,
                    newest bits low (tail-biting, no start state stored); step t of tile (r, c) holds the V weights
                    at row 16 r + (t V) // 16, columns 16 c + (t V) % 16 .. + V
           s_row: fp16 [N] row scales (finite, non-zero)
           out_signs: present iff rot_out > 1; output-side sign bits [N], encoded as a 'signs' part
    value  q = the code's u8 value of (state, step phase); w~ = fp32(fp32(fp32(q) - fp32(centre)) * fp32(unit)) *
           fp32(s_row)
  plain8   plain 8-bit matrix, rotated basis [N, K] (N, K positive multiples of 16)
    keys   rot_in, rot_out, sign_in (as packed)
    parts  s_row fp16 [N]; u8 [N, K] row-major (u in 0..255, q = u - 128); out_signs iff rot_out > 1
    value  w~ = fp32(s_row) * fp32(u - 128)
  int8row  int8-row lookup table (SPEC §5.3), shape [R, d] (d > 0)
    parts  scale fp16 [R] (finite, non-zero); u8 [R, d] row-major (u in 0..255, q = u - 128, unified with plain8)
    value  w = fp32(scale) * fp32(u - 128)
  packedrow  lookup table in any FITQ 1.0 trellis code type (SPEC §5.6), shape [R, d], d a positive multiple of 32
    keys   code (any FITQ 1.0 trellis code type: t2 | t2p5 | t3 | t3p5 | t4 | t5 | t6),
           effort, unit, centre, L, kS, V (as packed)
    parts  scale fp16 [R] (finite, non-zero); streams: per row tables.row_words(d, V, kS) u32 LE words:
           floor(d / 256) pieces of the code's W words, then the tail ring of r = d mod 256 values (r / V steps) in
           ceil(r kS / (32 V)) words, with all unused tail pad bits zero (a reader refuses non-zero pad bits);
           each piece is its own tail-biting stream (bits and states as packed, B = the piece's bit count, positions
           modulo B); step t of a piece holds values V t .. V t + V - 1 of the piece, step phase = t
    value  as packed with s_row := scale
  exact    a tensor as shipped (SPEC §5.4)
    keys   dtype (safetensors name: BOOL U8 I8 U16 I16 U32 I32 U64 I64 F16 BF16 F32 F64 F8_E4M3 F8_E5M2)
    parts  data: the tensor's raw little-endian bytes, row-major, numel * itemsize bytes
  signs    a stored sign vector of one rotation (SPEC §5.5)
    keys   n (= shape[0]), block (Hadamard block size, power of two dividing n)
    parts  bits: bit i = bit (i mod 32) of u32 LE word floor(i / 32) (LSB-first); bit 1 = multiply by -1; ceil(n / 32)
           words, unused high bits of the last word zero

Original basis: W = V^T W~ U with U = blockdiag(H_rot_in / sqrt(rot_in)) diag(s_in), V likewise with rot_out and
the out_signs (fitq.format.hadamard.unrotate_weight, fp64, then fp32).

Part byte counts (format rules; expected_size / calc_size use these, never the writer's offsets):
  streams (N/16)(K/16) * 4 * words; s_row 2 N; out_signs / bits 4 ceil(n / 32); plain8 u8 N K;
  table scale 2 R, int8row u8 R d, packedrow streams 4 R row_words(d, V, kS); exact data numel * itemsize.
File size = 16 + H + the payload end computed by laying out these counts by the rules above.
"""
from __future__ import annotations

from fitq.format import blockfp
from fitq.format.hadamard import RHT, unrotate_weight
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
    packed_row_qvalues,
    pieces,
    row_words,
    unpack_u6,
)
from fitq.format.header import (
    _LazyTorch,
    torch,
    FORMAT_MAGIC,
    FORMAT_NAME,
    FORMAT_VERSION,
    FILE_EXT,
    ALIGN,
    PREFIX_BYTES,
    TILE,
    ROW_CHUNK,
    ROW_CHUNK_ABOVE,
    WRITER_META_KEYS,
    WRITER_META_KEYS_10,
    READER_META_KEYS,
    WRITE_SNAPSHOTS,
    PLAN_SIDECAR_FORMAT,
    _HEX64_RE,
    STATS_NAME,
    SIG_PATTERN,
    WEIGHTS_NAME,
    SOURCE_FILES,
    SOURCE_REQUIRED,
    resolve_weights_path,
    _file_entry,
    source_files_meta,
    copy_source_files,
    check_source_files,
    DTYPE_ITEMSIZE,
    _DTYPES_CACHE,
    _DTYPE_NAMES_CACHE,
    _dtypes,
    _dtype_names,
    KIND_KEYS,
    COMMON_KEYS,
    MATRIX_KINDS,
    BLOCK_KINDS,
    KINDS_02,
    RETIRED_10,
    _KEY_LAYER_RE,
    Names,
    NAMES_01,
    HxFormatError,
    canonical_json,
    _align,
    _padded_header_len,
    _pow2,
    _layer_of_key,
    _check_little_endian,
    _CHOICES,
    code_choice,
    record_choice,
    stored_unit,
    check_stored_unit,
    words_per_stream,
    states_from_symbols,
    symbols_to_words,
    words_to_symbols,
    pack_signs,
    unpack_signs,
    _CHUNK_TILES,
    _states_int64,
    check_and_pack_rings,
    rings_to_states,
    check_and_pack_streams,
    streams_to_states,
    check_and_pack_rows,
    rows_to_states,
    split_ring_words,
    pack_fine_words,
    unpack_fine_words,
    check_and_pack_split_rings,
    split_rings_to_states,
    check_and_pack_split_streams,
    split_streams_to_states,
    check_and_pack_split_rows,
    split_rows_to_states,
    untile,
    dequant_packed,
    dequant_u8,
    rht_from_signs,
    _sign_bytes,
    part_sizes,
    _payload_end,
    record_fields,
    calc_size,
    expected_size,
    header,
    _as_bytes,
    _check_scale,
    _check_matrix_rot,
    _check_shape16,
    _code_fields,
    _u32_bytes,
    _check_refs,
    _close_checks,
    _check_snapshot,
    _layout,
    header10_text,
    _WS,
    _skip_ws,
    _value_end,
    _members,
    stored_spans,
    stored_weights_sha256,
    stored_signature10,
    weights_sha256_of,
    write_stats_sidecar,
    stats_of,
    _refuse_constant,
    _read_prefix_header,
    _read_prefix_header_text,
    _int,
    check_partial,
    FitqFormatError,
)

from fitq.format.writer import (
    FilePart,
    PrepackedRecord,
    PackedRecord,
    _encode_table,
    _encode_block,
    _part_view,
    _part_nbytes,
    _part_u8,
    _check_prepacked_meta,
    encode_record,
    pack_record,
    pack_packed_matrix_u32,
    plan_sidecar_path,
    write_plan_sidecar,
    save_prepacked_source,
    Writer,
    _parts_sha256,
    _reuse_hit,
    DirectWriter,
    load_source,
    _try_plan_sidecar,
    _plan_source,
    _pwrite_all,
    _unlink_source_with_sidecars,
    _put_source,
    _THREAD_ENV,
    _thread_env,
    _os_threads,
    _codes_snapshot,
    _POOL,
    _pool_init,
    _drain,
    WritePool,
    write,
    FitqWriter,
)

from fitq.format.reader import (
    HxUnknownRecord,
    _check_common,
    _check_entry,
    FRESH_S,
    verified_dir,
    hash_threads,
    HxFile,
    read,
    load,
    FitqFile,
)

from fitq.format.header import __getattr__ as _header_getattr


def __getattr__(name: str):
    return _header_getattr(name)
