# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Final FITQ container assembly: table encoding, ends quantization, sidecars, DirectWriter/WritePool, and verification."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import torch

from fitq.convert.cli_args import exact_stored, fp32_ieee, vision_record
from fitq.convert.runtime.version import deploy_record, version as converter_version
from fitq.convert.sources import pathfree
from fitq.format.codes import CodeChoice
from fitq.format.container import (
    STATS_NAME,
    WEIGHTS_NAME,
    DirectWriter,
    FilePart,
    Names,
    PrepackedRecord,
    WritePool,
    _parts_sha256,
    _unlink_source_with_sidecars,
    copy_source_files,
    load_source,
    plan_sidecar_path,
    read as fitq_read,
    source_files_meta,
    write_plan_sidecar,
    write_stats_sidecar,
)
from fitq.format.records import ExactTensor

DELETE_AS_WRITTEN_FREE_RATIO = 1.25
PREFLIGHT_LOW_DISK_RATIO = 2.1
SHM_STREAMS_HEADROOM_BYTES = 8 << 30       # 8 GiB free headroom on /dev/shm
SHM_STREAMS_RAM_HEADROOM_BYTES = 16 << 30  # 16 GiB host RAM headroom above 2-parity streams
SHM_STREAMS_PREFIX = "fitq-streams-"
TABLE_SHARD_ROWS = 2_097_152               # ~268 MB packed t4 rows per multi-GPU table shard


class InsufficientDiskError(RuntimeError):
    """Raised before writing model.fitq when free disk space is below the safety threshold without --low-disk."""


def resolve_auto_stream_roots(
    *,
    stream_dirs: str | None,
    tdir: Path,
    work: Path,
    sig: str,
    est_stream_bytes: int,
    keep_work: bool = False,
    is_worker: bool = False,
    resumed: bool = False,
    log=print,
    shm_root: Path | None = None,
    shm_free_override: int | None = None,
    avail_ram_override: int | None = None,
) -> tuple[dict[int, Path], Path | None]:
    """Resolve 2-parity stream directories, auto-routing to ``/dev/shm/fitq-streams-<hash>`` when safe headroom fits.

    - Explicit ``--stream-dirs`` always wins.
    - Existing ``<tdir>/streams/placement.json`` (resume or joining ``--worker``) or existing ``*.h[01].bin`` files on
      disk are preserved verbatim so crash-resume never switches drives mid-run.
    - ``--keep-work``, ``FITQ_SHM_STREAMS=0|off|false``, small/missing ``/dev/shm``, or insufficient host RAM
      seamlessly fall back to ``<tdir>/streams``.
    """
    from fitq.convert.runner import available_host_ram_bytes
    from fitq.convert.runtime.workers import PLACEMENT, stream_roots

    if stream_dirs is not None:
        return stream_roots(stream_dirs, tdir), None
    rec = Path(tdir) / "streams" / PLACEMENT
    if rec.is_file():
        have = json.loads(rec.read_text())
        r0, r1 = Path(have["h0"]), Path(have["h1"])
        auto_dir = r0 if (r0 == r1 and r0.name.startswith(SHM_STREAMS_PREFIX)) else None
        return {0: r0, 1: r1}, auto_dir
    disk_dir = Path(tdir) / "streams"
    if disk_dir.is_dir() and any(disk_dir.glob("*.h[01].bin")):
        return stream_roots(None, tdir), None
    if is_worker or keep_work or resumed or int(est_stream_bytes) <= 0:
        return stream_roots(None, tdir), None
    env_flag = os.environ.get("FITQ_SHM_STREAMS", "auto").strip().lower()
    if env_flag in ("0", "off", "false", "no"):
        return stream_roots(None, tdir), None
    shm_base = Path("/dev/shm") if shm_root is None else Path(shm_root)
    if not (shm_base.is_dir() and os.access(shm_base, os.W_OK | os.X_OK)):
        return stream_roots(None, tdir), None
    try:
        shm_free = int(shm_free_override) if shm_free_override is not None else int(shutil.disk_usage(shm_base).free)
    except OSError:
        return stream_roots(None, tdir), None
    two_par = int(2 * int(est_stream_bytes))
    if shm_free < two_par + SHM_STREAMS_HEADROOM_BYTES:
        return stream_roots(None, tdir), None
    avail_ram = int(avail_ram_override) if avail_ram_override is not None else available_host_ram_bytes()
    if avail_ram is not None and avail_ram < two_par + SHM_STREAMS_RAM_HEADROOM_BYTES:
        return stream_roots(None, tdir), None
    from fitq.convert.runtime.ux import make_fitq_shm_dir, write_shm_owner_meta

    tag = hashlib.sha256(f"{Path(work).resolve()}:{sig}".encode()).hexdigest()[:16]
    shm_dir = make_fitq_shm_dir("streams", tag, shm_root=shm_base)
    write_shm_owner_meta(shm_dir, kind="streams")
    log(
        f"streams: auto-routing 2-parity hidden states ({two_par / (1 << 30):.2f} GiB) to {shm_dir} "
        f"(/dev/shm free {shm_free / (1 << 30):.1f} GiB)"
    )
    return {0: shm_dir, 1: shm_dir}, shm_dir


def cleanup_auto_shm_streams(shm_dir: Path | None, streams: dict | None = None, *, keep: bool = False) -> None:
    """Close stream mmaps and remove an auto-routed ``/dev/shm/fitq-streams-*`` directory (used by atexit)."""
    if keep or shm_dir is None:
        return
    if streams:
        for st_obj in list(streams.values()):
            if hasattr(st_obj, "h") and isinstance(st_obj.h, dict):
                st_obj.h.clear()
        streams.clear()
        gc.collect()
    p = Path(shm_dir)
    if p.name.startswith(SHM_STREAMS_PREFIX) and p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


def estimate_planned_fitq_bytes(arch, st, choice, *, prot=None) -> int:
    """Fast header-only estimate of planned ``model.fitq`` size in bytes (reuses ``prot.file_bytes`` when present)."""
    if prot is not None and getattr(prot, "file_bytes", 0):
        return int(prot.file_bytes)
    bpw = float(getattr(choice, "bits_per_weight", 4.0))
    total = 0
    for k in arch.ck.map:
        info = arch.ck.info(k)
        n = 1
        for s in (info.get("shape") or ()):
            n *= int(s)
        _role, kind = st.classify(k)
        if kind == "exact":
            dt = str(info.get("dtype", "BF16"))
            eb = 4 if dt in ("F32", "I32") else (8 if dt in ("F64", "I64") else (1 if dt in ("U8", "I8", "BOOL") else 2))
            total += n * eb
        else:
            total += int(n * (bpw / 8.0) * 1.04)
    return int(total)


def preflight_disk_advisory(
    *,
    work: Path,
    folder: Path,
    planned_bytes: int,
    low_disk: bool,
    keep_work: bool = False,
    partial: bool = False,
    record_to: str | None = None,
    scratch_bytes: int = 0,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
    existing_layers_override: int | None = None,
) -> str | None:
    """Upfront disk headroom check before Layer 0: returns a loud WARNING advising ``--low-disk`` when tight, else None."""
    if low_disk or partial or record_to or int(planned_bytes) <= 0:
        return None
    out_probe = Path(folder)
    while not out_probe.exists() and out_probe != out_probe.parent:
        out_probe = out_probe.parent
    work_probe = Path(work)
    while not work_probe.exists() and work_probe != work_probe.parent:
        work_probe = work_probe.parent
    if same_fs_override is not None:
        same_fs = bool(same_fs_override)
    else:
        try:
            same_fs = (os.stat(work_probe).st_dev == os.stat(out_probe).st_dev)
        except OSError:
            same_fs = True
    if free_bytes_override is not None:
        free_bytes = int(free_bytes_override)
    else:
        try:
            free_bytes = int(shutil.disk_usage(out_probe).free)
        except OSError:
            return None
    existing_layers = (
        int(existing_layers_override)
        if existing_layers_override is not None
        else _dir_bytes(Path(work) / "layers")
    )
    planned = int(planned_bytes)
    scratch = max(0, int(scratch_bytes))
    if same_fs:
        need = max(
            int(PREFLIGHT_LOW_DISK_RATIO * planned),
            int(DELETE_AS_WRITTEN_FREE_RATIO * planned) + scratch,
        )
        if free_bytes + existing_layers >= need:
            return None
        action = (
            "Move --work to another drive or free disk space before continuing."
            if keep_work
            else "Pass --low-disk now, move --work to another drive, or free disk space before continuing."
        )
        return (
            f"WARNING: tight free disk space on target filesystem before Layer 0: "
            f"{free_bytes / 1e9:.2f} GB free vs ~{planned / 1e9:.2f} GB planned {WEIGHTS_NAME} "
            f"(~{need / 1e9:.2f} GB recommended without --low-disk"
            + (f", incl. ~{scratch / 1e9:.2f} GB scratch" if scratch > 0 else "")
            + ").\n"
            f"WARNING: Final assembly requires >= {DELETE_AS_WRITTEN_FREE_RATIO:.2f}x planned size free "
            f"alongside work/layers/*.pt and will refuse after conversion unless space is freed or --low-disk is set.\n"
            f"WARNING: {action}"
        )
    need_out = int(DELETE_AS_WRITTEN_FREE_RATIO * planned)
    if free_bytes >= need_out:
        return None
    return (
        f"WARNING: tight free disk space on output filesystem before Layer 0: "
        f"{free_bytes / 1e9:.2f} GB free vs ~{planned / 1e9:.2f} GB planned {WEIGHTS_NAME} "
        f"(~{need_out / 1e9:.2f} GB needed with {DELETE_AS_WRITTEN_FREE_RATIO:.2f}x margin). "
        f"Free space on {out_probe} before continuing."
    )


def prune_internal_hout_file(
    *,
    filename: str,
    layer_key: str,
    layer_file: Path,
    state: dict,
    work: Path,
    folder: Path,
    model_dir: Path,
    hout_dir: Path | None,
    hout_internal: bool,
    hout_legacy: bool = False,
    keep_work: bool = False,
    partial: bool = False,
    record_to: str | None = None,
    is_worker: bool = False,
    last_of_layer: bool = True,
) -> int:
    """Safely delete a single internal ``work/hout/<filename>`` file after its layer is atomically committed and saved.

    Deletes ONLY when EVERY guard holds:
      - ``hout_internal`` is True, not legacy, and ``hout_dir`` resolves strictly inside ``work`` (never overlapping
        ``folder`` or ``model_dir``),
      - ``not keep_work``, ``not partial``, ``not record_to``, ``not is_worker``, and ``last_of_layer`` is True,
      - ``layer_file`` exists on disk, ``state['layers'][layer_key] == 'assembled'``, and ``filename`` is already
        recorded in ``state['hout']['files_read']`` (caller MUST call ``save_state()`` BEFORE invoking this).

    Returns reclaimed bytes (0 if skipped or already deleted). Never deletes anything from an external ``--hout`` dir.
    """
    from fitq.convert.runtime.workers import LayerStatus

    if (not hout_internal or hout_legacy or hout_dir is None
            or keep_work or partial or record_to or is_worker or not last_of_layer):
        return 0
    if not layer_file.is_file():
        return 0
    if (state.get("layers") or {}).get(layer_key) != LayerStatus.ASSEMBLED.value:
        return 0
    hout_st = state.get("hout")
    if not isinstance(hout_st, dict) or filename not in (hout_st.get("files_read") or {}):
        return 0

    protected = [folder, model_dir]
    hpath = Path(hout_dir)
    try:
        wres = work.resolve()
        hres = hpath.resolve()
        if hres == wres or not hres.is_relative_to(wres):
            return 0
    except OSError:
        return 0
    if _path_overlaps(hpath, protected):
        return 0

    target = hpath / filename
    if not target.is_file():
        return 0
    try:
        tres = target.resolve()
        if tres == hres or not tres.is_relative_to(hres):
            return 0
    except OSError:
        return 0
    if _path_overlaps(target, protected):
        return 0

    try:
        nbytes = int(target.stat().st_size)
        target.unlink(missing_ok=True)
        return nbytes
    except OSError:
        return 0


def _dir_bytes(path: Path) -> int:
    """Return total logical byte size of a file or directory tree (0 if missing)."""
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return int(path.stat().st_size)
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += int((Path(root) / fn).stat().st_size)
            except OSError:
                pass
    return total


def _path_overlaps(target: Path, protected: list[Path]) -> bool:
    """Return True if deleting ``target`` could delete or contain any path in ``protected`` (or filesystem root)."""
    try:
        tres = target.resolve()
        if tres == tres.parent:
            return True
        for p in protected:
            pres = p.resolve()
            if tres == pres or pres.is_relative_to(tres):
                return True
    except OSError:
        return True
    return False


def _reclaim_pre_assembly_scratch(
    *,
    work: Path,
    tdir: Path,
    capd: Path,
    folder: Path,
    model_dir: Path,
    streams: dict,
    hsrc=None,
    hout_dir: Path | None = None,
    hout_internal: bool = False,
    round_from: str | None = None,
    record_to: str | None = None,
    keep_work: bool = False,
    partial: bool = False,
    log=print,
) -> int:
    """Reclaim finished scratch (streams, capture, internal hout) strictly BEFORE final model.fitq assembly.

    Never deletes anything when ``keep_work`` or ``partial`` is True, never deletes a ``--round-from`` /
    ``--record-to`` recording, never deletes a user-supplied external ``--hout`` directory, and never touches
    any path that overlaps the output folder or source model directory. Returns reclaimed bytes.
    """
    if keep_work or partial:
        return 0

    protected = [folder, model_dir]
    reclaimed = 0
    removed_labels: list[str] = []

    # 1. Close stream mmaps so Linux reclaims disk blocks immediately on unlink, then remove stream files/dir.
    extra_stream_files: list[Path] = []
    if streams:
        for st_obj in list(streams.values()):
            if hasattr(st_obj, "path") and callable(st_obj.path):
                for p_idx in (0, 1):
                    try:
                        extra_stream_files.append(Path(st_obj.path(p_idx)))
                    except Exception:
                        pass
            if hasattr(st_obj, "h") and isinstance(st_obj.h, dict):
                st_obj.h.clear()
        streams.clear()
        gc.collect()

    sdir = tdir / "streams"
    auto_shm_dirs: set[Path] = set()
    placement_p = sdir / "placement.json"
    if placement_p.is_file():
        try:
            have_p = json.loads(placement_p.read_text())
            for pv in have_p.values():
                pp = Path(pv)
                if pp.name.startswith(SHM_STREAMS_PREFIX):
                    auto_shm_dirs.add(pp)
        except (OSError, ValueError, TypeError):
            pass
    stream_reclaimed = 0
    if sdir.is_dir() and not _path_overlaps(sdir, protected):
        stream_reclaimed += _dir_bytes(sdir)
        shutil.rmtree(sdir, ignore_errors=True)
    for sf in extra_stream_files:
        if sf.parent.name.startswith(SHM_STREAMS_PREFIX):
            auto_shm_dirs.add(sf.parent)
        if sf.is_file() and not _path_overlaps(sf, protected):
            stream_reclaimed += _dir_bytes(sf)
            try:
                sf.unlink(missing_ok=True)
            except OSError:
                pass
    for adir in auto_shm_dirs:
        if adir.is_dir() and not _path_overlaps(adir, protected):
            stream_reclaimed += _dir_bytes(adir)
            shutil.rmtree(adir, ignore_errors=True)
    if stream_reclaimed > 0:
        reclaimed += stream_reclaimed
        removed_labels.append("streams")

    # 2. Remove transient capture & capshard directories (NEVER delete a --round-from / --record-to recording).
    if not round_from and not record_to:
        tcap = tdir / "capture"
        try:
            same_cap = capd.resolve() == tcap.resolve()
        except OSError:
            same_cap = False
        if same_cap and tcap.is_dir() and not _path_overlaps(tcap, protected):
            cap_b = _dir_bytes(tcap)
            shutil.rmtree(tcap, ignore_errors=True)
            reclaimed += cap_b
            if cap_b > 0:
                removed_labels.append("capture")
    tcs = tdir / "capshard"
    if tcs.is_dir() and not _path_overlaps(tcs, protected):
        from fitq.convert.runtime import capshard as _capshard
        cs_b = _dir_bytes(tcs)
        for sub_d in list(tcs.iterdir()):
            if sub_d.is_dir():
                _capshard.cleanup_accum(sub_d)
        shutil.rmtree(tcs, ignore_errors=True)
        reclaimed += cs_b
        if cs_b > 0:
            removed_labels.append("capshard")

    # 3. Close HoutSource and remove internal hout directory ONLY when built internally for this run.
    if hsrc is not None and hasattr(hsrc, "close") and callable(hsrc.close):
        hsrc.close()
    if hout_internal and hout_dir is not None:
        hpath = Path(hout_dir)
        try:
            wres = work.resolve()
            hres = hpath.resolve()
            in_work = hres != wres and hres.is_relative_to(wres)
        except OSError:
            in_work = False
        if in_work and hpath.is_dir() and not _path_overlaps(hpath, protected):
            hb = _dir_bytes(hpath)
            shutil.rmtree(hpath, ignore_errors=True)
            reclaimed += hb
            if hb > 0:
                removed_labels.append("hout")
        for aux_root, aux_name in ((work, "hout_in"), (tdir, "hout_work")):
            aux = aux_root / aux_name
            try:
                aux_ok = aux.is_dir() and aux.resolve() != aux_root.resolve() and aux.resolve().is_relative_to(aux_root.resolve())
            except OSError:
                aux_ok = False
            if aux_ok and not _path_overlaps(aux, protected):
                reclaimed += _dir_bytes(aux)
                shutil.rmtree(aux, ignore_errors=True)

    if reclaimed > 0:
        detail = f" ({', '.join(removed_labels)})" if removed_labels else ""
        log(f"pre-assembly cleanup: reclaimed {reclaimed / 1e9:.3f} GB of finished scratch{detail}")
    return reclaimed


def _resolve_assembly_disk_policy(
    *,
    layers_dir: Path,
    out_dir: Path,
    planned_bytes: int,
    low_disk: bool,
    keep_work: bool,
    partial: bool,
    save_orig: bool,
    fingerprint: bool,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
) -> tuple[str, int | None, bool]:
    """Decide final-assembly disk policy: ``('delete' | 'fail' | 'keep', free_bytes, same_fs)``.

    - ``low_disk`` + ``keep_work`` raises ``ValueError`` (mutually exclusive).
    - ``low_disk=True`` enables delete-as-written (``'delete'``) on full runs (not ``partial``/``save_orig``/``fingerprint``).
    - ``low_disk=False`` NEVER silently deletes layer checkpoints; if ``same_fs`` and
      ``free_bytes < int(1.25 * planned_bytes)``, returns ``'fail'`` so assembly refuses loudly before writing while
      leaving every ``work/layers/*.pt`` checkpoint intact for instant resume.
    """
    if low_disk and keep_work:
        raise ValueError(
            "--low-disk and --keep-work are mutually exclusive: --low-disk deletes layer checkpoints during final assembly"
        )
    if same_fs_override is not None:
        same_fs = bool(same_fs_override)
    else:
        try:
            same_fs = (
                layers_dir.exists()
                and out_dir.exists()
                and os.stat(layers_dir).st_dev == os.stat(out_dir).st_dev
            )
        except OSError:
            same_fs = False
    if free_bytes_override is not None:
        free_bytes: int | None = int(free_bytes_override)
    else:
        try:
            free_bytes = int(shutil.disk_usage(out_dir).free)
        except OSError:
            free_bytes = None

    if int(planned_bytes) <= 0:
        return "keep", free_bytes, same_fs
    if low_disk:
        if partial or save_orig or fingerprint:
            return "keep", free_bytes, same_fs
        return "delete", free_bytes, same_fs
    threshold = int(DELETE_AS_WRITTEN_FREE_RATIO * int(planned_bytes))
    if same_fs and free_bytes is not None and free_bytes < threshold:
        return "fail", free_bytes, same_fs
    return "keep", free_bytes, same_fs


def _format_low_disk_error(free_bytes: int, planned_bytes: int, layers_dir: Path) -> str:
    free_gb = free_bytes / 1e9
    plan_gb = planned_bytes / 1e9
    need_gb = (DELETE_AS_WRITTEN_FREE_RATIO * planned_bytes) / 1e9
    return (
        f"INSUFFICIENT FREE DISK SPACE before final assembly: {free_gb:.2f} GB free vs "
        f"{plan_gb:.2f} GB planned {WEIGHTS_NAME} ({need_gb:.2f} GB needed with "
        f"{DELETE_AS_WRITTEN_FREE_RATIO:.2f}x safety margin).\n"
        f"All quantized layer checkpoints in {layers_dir} were kept intact for instant resume.\n"
        f"To finish writing {WEIGHTS_NAME}, choose one of:\n"
        f"  1. Free disk space on the target filesystem and re-run the same command;\n"
        f"  2. Move --work to another drive and re-run; or\n"
        f"  3. Re-run the same command with --low-disk, which deletes each work/layers/*.pt "
        f"checkpoint immediately after copying it into {WEIGHTS_NAME} "
        f"(WARNING: resuming from a crash will not be possible if interrupted during final assembly)."
    )


def _format_low_disk_warning(free_bytes: int | None, planned_bytes: int) -> str:
    plan_gb = planned_bytes / 1e9
    space_info = (
        f" ({free_bytes / 1e9:.2f} GB free vs {plan_gb:.2f} GB planned {WEIGHTS_NAME})"
        if free_bytes is not None
        else f" ({plan_gb:.2f} GB planned {WEIGHTS_NAME})"
    )
    return (
        f"WARNING: --low-disk mode active{space_info}.\n"
        f"WARNING: Each work/layers/*.pt file will be deleted immediately after its bytes are written into "
        f"{WEIGHTS_NAME} to minimize peak disk usage.\n"
        f"WARNING: Resuming from a crash will NOT be possible if interrupted during final assembly."
    )


def table_key(k: str, unique_leaf: bool) -> str:
    """Short unique part key for a host-side lookup table tensor."""
    return k.split(".")[-2] if unique_leaf else k.replace(".", "_")


def _make_table_row_reader(arch, k: str):
    """Build a bounded row-slice reader ``read_rows(r0, r1) -> Tensor`` for checkpoint table ``k``."""
    import numpy as np

    if k in arch.ck.blocks:
        blk_src = arch.ck.blocks[k]

        def _read_rows(r0: int, r1: int, _src=blk_src):
            return torch.from_numpy(_src.values(None, slice(r0, r1)))

        return _read_rows
    mm = arch.ck.memmap(k)
    dt = arch.ck.dtype(k)

    def _read_rows(r0: int, r1: int, _mm=mm, _dt=dt):
        t = torch.from_numpy(np.array(_mm[r0:r1], copy=True))
        return t.view(torch.bfloat16) if _dt == "BF16" else t

    return _read_rows


def _ensure_staging_file(path: Path, nbytes: int) -> bool:
    """Ensure ``path`` exists with exact size ``nbytes``; returns True iff newly created or resized."""
    if path.is_file() and path.stat().st_size == nbytes:
        return False
    with open(path, "wb") as f:
        f.truncate(nbytes)
    return True


def _touch_done(path: Path) -> None:
    """Atomically create an empty ``.done`` marker file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(b"")
    os.replace(tmp, path)


def _table_shard_ranges(R: int, shard_rows: int) -> list[tuple[int, int]]:
    return [(r0, min(R, r0 + shard_rows)) for r0 in range(0, R, shard_rows)]


def _table_shard_tag(r0: int, r1: int) -> str:
    return f"r{r0}_{r1}"


def _cleanup_table_shard_scratch(tparts_dir: Path, key: str) -> None:
    shutil.rmtree(tparts_dir / f"{key}.shards", ignore_errors=True)
    for cp in tparts_dir.glob(f"{key}.r*_*.claim"):
        cp.unlink(missing_ok=True)
    for cp in tparts_dir.glob(f"{key}.s*.claim"):
        cp.unlink(missing_ok=True)


def _check_blocking_table_claims(tparts_dir: Path, sdir: Path, key: str, ranges: list[tuple[int, int]]) -> None:
    """Fail loudly if any unfinished shard is blocked by a foreign-host or corrupt claim (preserve live local claims)."""
    me = platform.node()
    for r0, r1 in ranges:
        tag = _table_shard_tag(r0, r1)
        if (sdir / f"{tag}.done").exists():
            continue
        cp = tparts_dir / f"{key}.{tag}.claim"
        if not cp.exists():
            continue
        try:
            doc = json.loads(cp.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, json.JSONDecodeError) as e:
            raise RuntimeError(
                f"table {key} shard [{r0}:{r1}] blocked by unreadable claim {cp} ({e}); "
                f"verify no live worker owns it and remove {cp} before resuming"
            ) from None
        host = doc.get("host") if isinstance(doc, dict) else None
        pid = doc.get("pid") if isinstance(doc, dict) else None
        if not isinstance(host, str) or not host or not isinstance(pid, int) or isinstance(pid, bool):
            raise RuntimeError(
                f"table {key} shard [{r0}:{r1}] blocked by malformed claim {cp}; "
                f"verify no live worker owns it and remove {cp} before resuming"
            )
        if host != me:
            raise RuntimeError(
                f"table {key} shard [{r0}:{r1}] blocked by foreign-host claim {cp} (owner host={host!r}, pid={pid}, "
                f"current host={me!r}); confirm no live worker is running on {host!r} and remove {cp} "
                f"(or resume via 'fitq quantize') before retrying"
            )


def work_table_shards(
    arch,
    st,
    a,
    dev: str,
    tparts_dir: Path,
    log,
    *,
    who: str = "worker",
    only_key: str | None = None,
    on_active=None,
) -> bool:
    """Claim and encode open row shards posted under ``TABLE.parts/<key>.shards/manifest.json``."""
    from fitq.convert.runtime.workers import claim_file, is_claimable
    from fitq.format.tables import encode_table_range_to_pwrite

    if not tparts_dir.is_dir():
        return False
    names = Names.of(st.record_names())
    c = a.table_choice
    did = False
    for mp in sorted(tparts_dir.glob("*.shards/manifest.json")):
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        key = str(man.get("key") or "")
        if not key or (only_key is not None and key != only_key) or (tparts_dir / f"{key}.pt").exists():
            continue
        sdir = mp.parent
        R, d = int(man["shape"][0]), int(man["shape"][1])
        shard_rows = int(man["shard_rows"])
        k = str(man["name"])
        scale_staging = tparts_dir / str(man["scale_staging"])
        data_staging = tparts_dir / str(man["data_staging"])
        ranges = _table_shard_ranges(R, shard_rows)
        n_shards = len(ranges)
        open_shards = [
            (j, r0, r1) for j, (r0, r1) in enumerate(ranges)
            if is_claimable(tparts_dir / f"{key}.{_table_shard_tag(r0, r1)}.claim",
                            sdir / f"{_table_shard_tag(r0, r1)}.done")
        ]
        if not open_shards:
            continue
        read_rows = _make_table_row_reader(arch, k)
        for j, r0, r1 in open_shards:
            if not mp.is_file() or (tparts_dir / f"{key}.pt").exists():
                break
            tag = _table_shard_tag(r0, r1)
            done_p = sdir / f"{tag}.done"
            claim_p = tparts_dir / f"{key}.{tag}.claim"
            if done_p.exists() or not claim_file(claim_p) or done_p.exists():
                continue
            t0 = time.time()
            encode_table_range_to_pwrite(
                k, (R, d), r0, r1, read_rows, c, scale_staging, data_staging, names, role="table", device=dev
            )
            _touch_done(done_p)
            log(f"{who}: table {key} shard {j + 1}/{n_shards} [{r0}:{r1}] ({time.time() - t0:.1f}s)")
            if on_active is not None:
                on_active()
            did = True
    return did


def encode_tables(
    arch,
    st,
    tables: list[str],
    a,
    dev: str,
    clock,
    chunk_store_cls,
    log,
) -> bool:
    """Encode host-side n-gram lookup tables (e.g. PLE / Engram) into TABLE.parts/. Returns unique_leaf."""
    unique_leaf = len({k.split(".")[-2] for k in tables}) == len(tables)
    if a.table != "exact" and tables:
        from fitq.convert.runtime.atomic import atomic_write_json
        from fitq.format.tables import (
            encode_table_range_to_pwrite,
            int6_rows,
            int8_rows,
            packed_rows,
            table_wire_spec,
        )

        names = Names.of(st.record_names())
        tstore = chunk_store_cls("TABLE")
        use_workers = bool(getattr(a, "expert_workers", False))
        with clock.phase("rounding"):
            for k in tables:
                key = table_key(k, unique_leaf)
                pt_p = tstore.dir / f"{key}.pt"
                sdir = tstore.dir / f"{key}.shards"
                if pt_p.exists():
                    if not plan_sidecar_path(pt_p).is_file() and (tstore.dir / f"{key}.scale.bin").is_file():
                        recs = load_source(pt_p)
                        if recs and all(isinstance(r, PrepackedRecord) for r in recs):
                            write_plan_sidecar(pt_p, recs, names)
                    _cleanup_table_shard_scratch(tstore.dir, key)
                    continue
                tstore.before()
                c = a.table_choice
                sh = arch.ck.shape(k)
                if len(sh) == 2:
                    R, d = int(sh[0]), int(sh[1])
                    entry, data_key, scale_bytes, data_bytes = table_wire_spec(k, (R, d), c, names, role="table")
                    scale_staging = tstore.dir / f"{key}.scale.bin.staging"
                    data_staging = tstore.dir / f"{key}.{data_key}.bin.staging"
                    sharded = use_workers and R > TABLE_SHARD_ROWS
                    ranges = _table_shard_ranges(R, TABLE_SHARD_ROWS) if sharded else [(0, R)]
                    expected_man = {
                        "name": k,
                        "key": key,
                        "shape": [R, d],
                        "scale_staging": scale_staging.name,
                        "data_staging": data_staging.name,
                        "shard_rows": TABLE_SHARD_ROWS,
                        "n_shards": len(ranges),
                    }
                    mp = sdir / "manifest.json"
                    staging_ok = (
                        scale_staging.is_file() and scale_staging.stat().st_size == scale_bytes
                        and data_staging.is_file() and data_staging.stat().st_size == data_bytes
                    )
                    man_ok = False
                    if sharded and staging_ok and mp.is_file():
                        try:
                            man_ok = (json.loads(mp.read_text(encoding="utf-8")) == expected_man)
                        except (OSError, json.JSONDecodeError):
                            man_ok = False
                    if not staging_ok or (sharded and not man_ok):
                        # Invalidate manifest, completion markers, and claims BEFORE recreating staging files so a
                        # crash during staging creation can never leave stale .done markers paired with zero-filled bytes.
                        mp.unlink(missing_ok=True)
                        _cleanup_table_shard_scratch(tstore.dir, key)
                        scale_staging.unlink(missing_ok=True)
                        data_staging.unlink(missing_ok=True)
                        _ensure_staging_file(scale_staging, scale_bytes)
                        _ensure_staging_file(data_staging, data_bytes)
                    if sharded:
                        sdir.mkdir(exist_ok=True)
                        if not man_ok:
                            atomic_write_json(mp, expected_man)
                        sleep_s = 0.2
                        while not all((sdir / f"{_table_shard_tag(r0, r1)}.done").exists() for r0, r1 in ranges):
                            if work_table_shards(arch, st, a, dev, tstore.dir, log, who="lead", only_key=key):
                                sleep_s = 0.2
                                continue
                            _check_blocking_table_claims(tstore.dir, sdir, key, ranges)
                            time.sleep(sleep_s)
                            sleep_s = min(1.0, sleep_s * 1.5)
                        mp.unlink(missing_ok=True)
                    else:
                        read_rows = _make_table_row_reader(arch, k)
                        encode_table_range_to_pwrite(
                            k, (R, d), 0, R, read_rows, c, scale_staging, data_staging, names, role="table", device=dev
                        )
                    sha = _parts_sha256({
                        "scale": FilePart(str(scale_staging), scale_bytes),
                        data_key: FilePart(str(data_staging), data_bytes),
                    })
                    scale_final = tstore.dir / f"{key}.scale.bin"
                    data_final = tstore.dir / f"{key}.{data_key}.bin"
                    os.replace(scale_staging, scale_final)
                    os.replace(data_staging, data_final)
                    trec = PrepackedRecord(
                        name=k,
                        entry=entry,
                        parts={
                            "scale": FilePart(scale_final.name, scale_bytes),
                            data_key: FilePart(data_final.name, data_bytes),
                        },
                        sha256=sha,
                        record_name=k,
                        names_meta=names.meta(),
                    )
                    tstore.save(key, trec)
                    write_plan_sidecar(pt_p, load_source(pt_p), names)
                    _cleanup_table_shard_scratch(tstore.dir, key)
                    del trec
                else:
                    E = arch.ck.get(k).to(dev)
                    if isinstance(c, CodeChoice):   # packedrow
                        trec, _ = packed_rows(k, E, role="table", device=dev, choice=c, need_recon=False)
                    else:
                        trec, _ = (int8_rows if c == "int8row" else int6_rows)(k, E, role="table")
                    del E
                    tstore.save(key, trec)
                    del trec
        log(f"n-gram table: {len(tables)} shards as {a.table}")
    return unique_leaf


def assemble_and_write(
    *,
    a,
    arch,
    st,
    tables: list[str],
    tbl_unique_leaf: bool,
    work: Path,
    tdir: Path,
    capd: Path,
    folder: Path,
    out: Path,
    todo: list[int],
    partial: bool,
    ends_too: bool,
    par: int,
    streams: dict,
    ctx,
    choice,
    rec: dict,
    role_choice: dict,
    width_choice: dict,
    mtp_choice,
    head_choice,
    prot,
    state: dict,
    sig: str,
    model_id: dict,
    text: dict,
    cov: dict,
    model_sums,
    trim,
    precision: dict,
    hsrc,
    qual,
    clock,
    dev: str,
    t0: float,
    chunk_store_cls,
    shared_chunk_store_cls,
    embedding_record,
    atomic_write_json,
    log,
    verify_prepacked: bool = False,
    hout_dir: Path | None = None,
    hout_internal: bool = False,
    free_bytes_override: int | None = None,
    same_fs_override: bool | None = None,
    ends: dict | None = None,
    on_head_done=None,
    on_done=None,
) -> None:
    """Quantize ends (lm_head + embedding) if not precomputed, assemble metadata/sidecars, write model.fitq, and verify."""
    from fitq.convert.ends import convert_ends
    from fitq.convert.protect import table as protect_table

    if not (Path(a.model) / "LICENSE").is_file():
        log(f"WARNING: {a.model} has no LICENSE file: the output folder will carry none (check the model license "
            f"requirements for redistribution)")
    if ends is None:
        with clock.phase("rounding"):
            head_store = shared_chunk_store_cls("HEAD", lead=True) if a.expert_workers else chunk_store_cls("HEAD")
            ends = (convert_ends(arch, streams.get("base"), par, ctx, a, log, head_choice=head_choice,
                                 store=head_store, emb_rec=embedding_record(),
                                 head_cap_dir=(capd / "HEAD.dshards") if a.expert_workers else None,
                                 sig=sig) if ends_too
                    else {"records": [], "stats": {}})
            if ends_too:
                atomic_write_json(work / "layers" / "HEAD.done", {"sig": sig, "done": True})
                if on_head_done is not None:
                    on_head_done()
    from fitq.convert.enc.pmvit import clear_workspaces
    clear_workspaces()
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    # Only functions of the inputs go into the file (identical conversions produce identical files);
    # host, GPU, and timings go into the work directory's run.json.
    stats = {k: {kk: vv for kk, vv in v.items() if kk != "sec"} for k, v in (state["stats"] | ends["stats"]).items()}
    if fp32_ieee(set_=False) != precision:
        raise SystemExit("fp32 precision settings changed during the conversion")
    meta = dict(converter=converter_version(), signature_inputs=state["inputs"], signature_sha256=sig,
                recipe=rec, code=choice.describe(), model=model_id, text=pathfree(text), coverage=pathfree(cov),
                hout=state["hout"], seeds={"rotation": a.seed, "hout_labels": a.hout_seed},
                rotation={"rht": True, "had_block_in": a.rot_in_max, "had_block_out": a.rot_out_max,
                          **({"had_block_in_sharded": int(a.rot_in_sharded_max)}
                             if getattr(a, "rot_in_sharded_max", None) is not None else {}),
                          **({"tp_safe": int(a.tp_safe)} if getattr(a, "tp_safe", 1) > 1 else {})},
                stats=stats, num_experts=st.value(arch.tc, "num_experts"),
                experts_per_token=st.value(arch.tc, "experts_per_token"),
                activation_route="a8",   # SPEC §9.2: A8 arithmetic; engines may run A16
                partial=(dict({"layers": sorted(todo)}, **({"ends": True} if a.with_ends else {})) if partial
                         else None),
                model_sums=model_sums,                         # checkpoint matched checksum record
                **({"trim": trim} if trim else {}),            # cut checkpoint marker
                source_files=source_files_meta(a.model))       # source files copied beside model.fitq
    if a.format in ("0.2", "1.0"):   # 1.0 = FITQ 1.0 header form
        meta["snapshot"] = a.format
    file_names = Names.of(st.record_names())   # SPEC §4.2.3: meta.names is always explicit in FITQ 1.0
    meta["names"] = file_names.as_dict()
    for line in protect_table(stats):   # --protect: what was protected, at what width, at what cost (estimate)
        log(f"protect: {line}")
    if prot is not None and prot.mode == "off" and prot.would:   # --protect off: what the auto rule would have done
        for line in protect_table(prot.would):
            log(f"would protect (auto rule, this job): {line}")
    prot_exact = exact_stored(stats, width_choice)
    if a.stop_before_write and dev != "cpu":   # release the GPU: the rest is disk and CPU (rerun with --device cpu)
        log("rounding complete; stopping before the write (exit 4): rerun the same command with --device cpu")
        sys.exit(4)
    # Reclaim finished scratch (streams, capture, internal hout) strictly BEFORE DirectWriter writes model.fitq.
    _reclaim_pre_assembly_scratch(
        work=work,
        tdir=tdir,
        capd=capd,
        folder=folder,
        model_dir=Path(a.model),
        streams=streams,
        hsrc=hsrc,
        hout_dir=hout_dir,
        hout_internal=hout_internal,
        round_from=getattr(a, "round_from", None),
        record_to=getattr(a, "record_to", None),
        keep_work=bool(a.keep_work),
        partial=bool(partial),
        log=log,
    )
    with clock.phase("writing"):
        folder.mkdir(parents=True, exist_ok=True)
        src_files = dict(meta["source_files"])   # model's own files, copied byte-exact from source directory
        if a.format == "1.0":   # SPEC §4.2.1: stats leave the 1.0 header for the sidecar, listed in meta.source_files
            stats_extra = None
            if getattr(a, "text", None):
                tman = Path(a.text) / "manifest.json"
                if tman.is_file():
                    try:
                        dh = json.loads(tman.read_text(encoding="utf-8")).get("calib_doc_hashes")
                        if isinstance(dh, list) and dh:
                            stats_extra = {"calib_doc_hashes": sorted({str(x) for x in dh if isinstance(x, str) and x})}
                    except Exception:
                        pass
            meta["source_files"] = dict(
                src_files, **{STATS_NAME: write_stats_sidecar(folder, meta.pop("stats"), extra=stats_extra)}
            )
        files = [work / "layers" / f"L{l:03d}.pt" for l in todo]
        if ends_too and arch.has_mtp and mtp_choice is not None:
            files.append(work / "layers" / "MTP.pt")
        tparts = ([work / "layers" / "TABLE.parts" / f"{table_key(k, tbl_unique_leaf)}.pt" for k in tables]
                  if ends_too and a.table != "exact" else [])

        def _resolve_deletable_sources(planned_bytes: int) -> set[Path]:
            policy, free_b, _same_fs = _resolve_assembly_disk_policy(
                layers_dir=work / "layers",
                out_dir=out.parent,
                planned_bytes=planned_bytes,
                low_disk=bool(getattr(a, "low_disk", False)),
                keep_work=bool(a.keep_work),
                partial=bool(partial),
                save_orig=bool(a.save_orig),
                fingerprint=bool(a.fingerprint),
                free_bytes_override=free_bytes_override,
                same_fs_override=same_fs_override,
            )
            if policy == "fail":
                assert free_b is not None
                raise InsufficientDiskError(_format_low_disk_error(free_b, planned_bytes, work / "layers"))
            if policy != "delete":
                return set()
            log(_format_low_disk_warning(free_b, planned_bytes))
            layers_root = (work / "layers").resolve()
            reuse_res = Path(a.write_reuse).resolve() if a.write_reuse else None
            out_set: set[Path] = set()
            for p in files + tparts:
                try:
                    pres = p.resolve()
                except OSError:
                    continue
                if pres == layers_root or not pres.is_relative_to(layers_root):
                    continue
                if reuse_res is not None and pres == reuse_res:
                    continue
                out_set.add(p)
            return out_set

        def records_out():
            """Every record of the file, same sequence on every call; raises if a checkpoint tensor would be missing."""
            names_done = set()
            for f in files:
                d = torch.load(f, weights_only=False)
                for r in d["records"]:
                    names_done.add(getattr(r, "name", None))
                    yield r
                del d
            for r in ends["records"]:
                names_done.add(getattr(r, "name", None))
                yield r
            if ends_too and a.table != "exact":
                for k in tables:
                    names_done.add(k)
                    yield load_source(work / "layers" / "TABLE.parts" / f"{table_key(k, tbl_unique_leaf)}.pt")[0]
            yield from exact_records(names_done)

        def main_records(file_names_fn):
            """--write-procs > 1: records_out() without the work-directory files (WritePool handles file sources)."""
            yield from ends["records"]
            names_done = set(file_names_fn()) | {getattr(r, "name", None) for r in ends["records"]} | (
                set(tables) if tparts else set())
            yield from exact_records(names_done)

        def exact_records(names_done):
            # Every checkpoint tensor is accounted for: quantised (records), or exact by its role
            for k in sorted(arch.ck.map):
                role, kind = st.classify(k)
                if a.mtp == "omit" and role in ("mtp", "mtp_experts", "mtp_fc"):
                    continue   # --mtp omit: all mtp.* tensors omitted (external drafter; 0 MTP tensors written)
                if a.vision == "omit" and role == "vision":
                    continue   # --vision omit: all vision-tower tensors omitted (text-only file)
                if a.mtp == "asshipped" and role in ("mtp", "mtp_experts", "mtp_fc"):
                    kind = "exact"   # --mtp asshipped: the MTP block as shipped (per-expert tensors too)
                if role == "table":
                    kind = a.table
                if role_choice.get(role) == "exact" or k in prot_exact or f"{k}.weight" in prot_exact:
                    kind = "exact"   # --role-code ROLE=exact / --protect: tensor as shipped (not rounded in layers)
                if partial:   # a layer set: exact tensors of those layers (+ with --with-ends everything outside them)
                    mm = st.layer_re.match(k)
                    outside = not mm or (a.with_ends and role in ("table", "table_const"))
                    if outside and not a.with_ends:
                        continue
                    if not outside and (int(mm.group(1)) not in todo or kind != "exact"):
                        continue
                if kind == "exact":
                    if k in names_done:
                        continue
                    names_done.add(k)
                    if role == "vision" and a.vision != "exact":
                        yield vision_record(k, arch.ck.get(k), a.vision)
                    else:
                        yield ExactTensor(
                            name=k,
                            tensor=arch.ck.get(k),
                            role="mtp" if role in ("mtp_experts", "mtp_fc") else role,
                        )
                elif role in ("experts", "mtp_experts"):
                    continue    # fused / per-expert source tensors: stored per expert, gate and up stacked
                elif (k not in names_done
                      and not (not k.endswith(".weight") and f"{k}.weight" in names_done)
                      and not (role == "head" and arch.tied)):
                    raise RuntimeError(f"checkpoint tensor {k} (role {role}, kind {kind}) was not written")

        # Written once (no spool): prepacked sources skip pass-1 payload read & double pack/hash; verify_prepacked=False
        # trusts records just packed by save_prepacked_source in this process, while resumed runs re-verify disk blobs.
        w = DirectWriter(out, file_names, reuse=a.write_reuse, verify_prepacked=verify_prepacked)
        t_w = time.time()
        if a.write_procs is None:   # default: 12 processes x 2 threads, fewer when fewer cores are available
            ncores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            a.write_procs = min(12, ncores // 2)
            a.write_procs, a.write_threads = (a.write_procs, 2) if a.write_procs > 1 else (1, 1)
        wstats = None
        if a.write_procs == 1:
            for r in records_out():
                w.plan(r)
            log(f"writing: {len(w.entries)} tensors planned ({time.time() - t_w:.0f}s)")
            try:
                w.begin(meta)
                try:
                    deletable = _resolve_deletable_sources(int(w.total))
                except InsufficientDiskError:
                    w.abort()
                    w.tmp.unlink(missing_ok=True)
                    raise
                copy_source_files(a.model, folder, src_files)
                names_done = set()
                for f in files:
                    d = torch.load(f, weights_only=False)
                    for r in d["records"]:
                        names_done.add(getattr(r, "name", None))
                        w.put(r)
                    del d
                    if f in deletable:
                        w._f.flush()
                        _unlink_source_with_sidecars(f)
                for r in ends["records"]:
                    names_done.add(getattr(r, "name", None))
                    w.put(r)
                if ends_too and a.table != "exact":
                    for k, tp in zip(tables, tparts):
                        names_done.add(k)
                        trec = load_source(tp)[0]
                        w.put(trec)
                        if tp in deletable:
                            w._f.flush()
                            owned_bins = (
                                [Path(v.path) for v in trec.parts.values() if isinstance(v, FilePart)]
                                if isinstance(trec, PrepackedRecord) else ()
                            )
                            _unlink_source_with_sidecars(tp, extra_paths=owned_bins)
                for r in exact_records(names_done):
                    w.put(r)
                w.finish()
            finally:
                w.abort()
        else:
            ncores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            if a.write_procs * a.write_threads > ncores:
                raise SystemExit(f"--write-procs {a.write_procs} x --write-threads {a.write_threads} > the {ncores} cores "
                                 f"this process may use")
            try:
                with WritePool(w, files + tparts, a.write_procs, a.write_threads) as pool:
                    pool.plan(main_records)
                    log(f"writing: {len(w.entries)} tensors planned ({time.time() - t_w:.0f}s, {a.write_procs} "
                        f"processes x {a.write_threads} threads)")
                    log(f"write pool {pool.summary('plan')}")
                    w.begin(meta)
                    try:
                        deletable = _resolve_deletable_sources(int(w.total))
                    except InsufficientDiskError:
                        w.abort()
                        w.tmp.unlink(missing_ok=True)
                        raise
                    copy_source_files(a.model, folder, src_files)
                    pool.put(main_records, delete_sources=(deletable if deletable else False))
                    log(f"write pool {pool.summary('put')}")
                    wstats = pool.stats
                w.finish()
            finally:
                w.abort()
    clock.progress(complete=not partial)
    if on_done is not None:
        on_done()
    if w.reuse is not None:
        pooled = sum(s.get("reused", 0) for s in (wstats if a.write_procs > 1 else {}).get("put", []))
        log(f"write reuse: {w.reuse.hits} records ({w.reuse.bytes / 1e9:.3f} GB) copied from {w.reuse.ref} in this "
            f"process; {pooled} in the pool processes")
    log(f"wrote {folder}: {WEIGHTS_NAME} ({out.stat().st_size / 1e9:.3f} GB) + {len(meta['source_files'])} model files")
    log(clock.summary())
    atomic_write_json(work / "run.json", dict(
        converter=converter_version(), deploy=deploy_record(), host=platform.node(),
        gpu=torch.cuda.get_device_name(0) if dev.startswith("cuda") else None, seconds_this_job=time.time() - t0,
        write_procs=a.write_procs, write_threads=a.write_threads if a.write_procs > 1 else None,
        write_pool=wstats if a.write_procs > 1 else None,
        paths=dict(model=a.model, text=a.text, text_legacy=a.text_legacy, coverage=a.coverage, hout=a.hout or
                   (str(work / "hout") if hsrc is not None and not getattr(a, "hout_legacy", None) else getattr(a, "hout_legacy", None)), out=str(out),
                   work=str(work), transient=str(tdir)),
        clock=clock.d, stats=state["stats"] | ends["stats"], quality=qual.summary(), pipeline=a.pipeline,
        capture_spill=a.capture_spill, capture_shards=a.capture_shards), indent=1, default=str)
    _cleanup_work_after_verify(
        out, folder, work, tdir,
        keep_work=(a.keep_work or getattr(a, "defer_work_cleanup", False) or partial or a.save_orig or a.fingerprint),
        log=log,
    )


def _cleanup_work_after_verify(out: Path, folder: Path, work: Path, tdir: Path | None = None,
                               keep_work: bool = False, log=print) -> bool:
    """Verify final model.fitq is readable and complete, then remove the work directory unless keep_work is True.
    Never removes work if verification fails, if work contains folder, or if keep_work is True. Returns True if removed."""
    if keep_work:
        return False
    if not out.is_file() or out.stat().st_size < 16:
        raise RuntimeError(f"{out}: post-write verification failed (missing or truncated); work dir {work} retained")
    with fitq_read(out) as verified:
        if not verified.tensors:
            raise RuntimeError(f"{out}: post-write verification failed (0 tensors); work dir {work} retained")
    wres, fres = work.resolve(), folder.resolve()
    if wres == fres or fres.is_relative_to(wres):
        log(f"work dir {work} overlaps output {folder}; retained")
        return False
    shutil.rmtree(work)
    if tdir is not None and tdir.resolve() != wres and tdir.resolve() != fres and not fres.is_relative_to(tdir.resolve()):
        tcs = tdir / "capshard"
        if tcs.is_dir():
            from fitq.convert.runtime import capshard as _capshard
            for sub_d in list(tcs.iterdir()):
                if sub_d.is_dir():
                    _capshard.cleanup_accum(sub_d)
        for sub in ("streams", "capture", "capshard", "hout_work"):
            if (tdir / sub).is_dir():
                shutil.rmtree(tdir / sub, ignore_errors=True)
        if tdir.is_dir() and not any(tdir.iterdir()):
            tdir.rmdir()
    log(f"cleaned up verified work dir {work} (pass --keep-work to retain)")
    return True
