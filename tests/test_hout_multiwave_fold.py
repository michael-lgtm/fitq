"""Regression tests for multi-wave hout folding + FOLLOW_CONSUME orchestration
and partial-wave --row-range merge bit-exactness."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from fitq.convert.hout_plan import (
    BUILDER,
    VERSION,
    HoutError,
    _is_stub,
    _kl_mask_sha256,
    _mask_sha256,
    atomic_hash_torch_save,
    ids_sha256,
    merge,
    merge_follow,
)
from fitq.convert.runtime.subprocess_orch import run_parallel_shard_merge


def _write_fake_shard(
    shard_dir: Path,
    *,
    ids_slice: torch.Tensor,
    kl_slice: torch.Tensor,
    vm_slice: torch.Tensor,
    row0: int,
    text: dict,
    seed: int,
    layer_payloads: dict[str, dict],
) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for fname, payload in layer_payloads.items():
        files[fname] = atomic_hash_torch_save(payload, shard_dir / fname)
    n_rows, seq_len = ids_slice.shape
    model_meta = {"model_type": "deepseek_v41", "layers": len(layer_payloads), "hidden": 16}
    sig = {
        "builder": BUILDER,
        "version": VERSION,
        "model": model_meta,
        "seq_len": seq_len,
        "seed": seed,
        "text": dict(text),
        "rows": n_rows,
        "rows_sha256": ids_sha256(ids_slice),
        "kl_mask_sha256": _kl_mask_sha256(kl_slice),
    }
    man = {
        "builder": BUILDER,
        "version": VERSION,
        "model": model_meta,
        "text": dict(text),
        "rows": n_rows,
        "seq_len": seq_len,
        "seed": seed,
        "rows_sha256": ids_sha256(ids_slice),
        "files": files,
        "row0": row0,
        "commit": "pkg-deadbeef",
        "seconds": {"fwd": [1.5, 2.0], "head": [0.4], "mtp": [], "bwd": [2.5, 3.0]},
        "labels": {"trunk": "sampled"},
        "arithmetic": "split",
        "arith": {"experts": "off", "sums": "split"},
        "code_sha256": {"hout": "0" * 64},
        "kl_mask_sha256": _kl_mask_sha256(kl_slice),
        "signature": sig,
    }
    if not bool(vm_slice.all().item()):
        vm_sha = _mask_sha256(vm_slice)
        man["valid_mask_sha256"] = vm_sha
        sig["valid_mask_sha256"] = vm_sha
    (shard_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def test_partial_wave_fold_then_final_merge_is_bit_exact(tmp_path: Path):
    """Folding wave 1 (shards 0..3) via merge_follow --consume and then merging
    [hout_wave_0, shards 4..7] produces 0-bit identical layer files and manifests
    to a single-pass merge of all 8 shards, while stubbing consumed shard files."""
    g = torch.Generator().manual_seed(2026)
    total_rows, seq_len = 32, 8
    ids = torch.randint(0, 500, (total_rows, seq_len), generator=g, dtype=torch.int32)
    kl_mask = torch.randint(0, 2, (total_rows, seq_len), generator=g, dtype=torch.bool)
    valid_mask = torch.ones((total_rows, seq_len), dtype=torch.bool)
    # Mix partial-False and all-True slices across shards.
    valid_mask[0:4, -2:] = False
    valid_mask[20:24, -1:] = False
    text = {"text_id": "unit", "ids_sha256": ids_sha256(ids), "rows": total_rows, "base_ids_sha256": ids_sha256(ids)}
    seed = 0

    ranges = [(i * 4, (i + 1) * 4) for i in range(8)]
    payloads_per_shard = []
    for i in range(8):
        payloads_per_shard.append({
            "layer000.pt": {
                "dense": {"wq": torch.randn(4, 4, generator=g, dtype=torch.float32)},
                "experts": {
                    "Rg": torch.randn(2, 4, generator=g, dtype=torch.float32),
                    "Ru": torch.randn(2, 4, generator=g, dtype=torch.float32),
                    "Rd": torch.randn(2, 4, generator=g, dtype=torch.float32),
                    "Ad": torch.randn(2, 4, generator=g, dtype=torch.float32),
                    "gsum": torch.randn(2, generator=g, dtype=torch.float32),
                    "n": torch.randint(1, 5, (2,), generator=g, dtype=torch.int64),
                    "ntok": 10 + i,
                },
            },
            "layer001.pt": {
                "dense": {"wo": torch.randn(4, 4, generator=g, dtype=torch.float64)},
            },
        })

    ref_shards = []
    fold_shards = []
    for i, (r0, r1) in enumerate(ranges):
        for root, bucket in ((tmp_path / "ref", ref_shards), (tmp_path / "fold", fold_shards)):
            sdir = root / f"hout_shard_{i}"
            _write_fake_shard(
                sdir,
                ids_slice=ids[r0:r1],
                kl_slice=kl_mask[r0:r1],
                vm_slice=valid_mask[r0:r1],
                row0=r0,
                text=text,
                seed=seed,
                layer_payloads=payloads_per_shard[i],
            )
            bucket.append(sdir)

    out_ref = tmp_path / "ref" / "hout"
    merge(ref_shards, out_ref, ids, text, seed=seed, log=lambda _m: None, procs=1, kl_mask=kl_mask, valid_mask=valid_mask)

    # Fold wave 0 (shards 0..3 -> rows 0:16) with consume=True.
    wave0_dir = tmp_path / "fold" / "hout_wave_0"
    merge_follow(
        fold_shards[:4],
        wave0_dir,
        ids[0:16],
        text,
        seed=seed,
        log=lambda _m: None,
        consume=True,
        poll_sec=0.01,
        procs=1,
        kl_mask=kl_mask[0:16],
        valid_mask=valid_mask[0:16],
        row0=0,
    )
    # Every wave-0 shard .pt file must now be stubbed, and dict-of-lists seconds aggregated.
    for sdir in fold_shards[:4]:
        for fname in ("layer000.pt", "layer001.pt"):
            assert _is_stub(sdir / fname), f"expected consumed stub at {sdir / fname}"
    man_w0 = json.loads((wave0_dir / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(man_w0["seconds"], dict) and len(man_w0["seconds"]["fwd"]) == 8

    # Half-folded resume test: deleting wave0 manifest.json (while layer*.pt + follow.json
    # and stubbed source shards + manifests remain) must reconstruct manifest.json cleanly.
    (wave0_dir / "manifest.json").unlink()
    merge_follow(
        fold_shards[:4],
        wave0_dir,
        ids[0:16],
        text,
        seed=seed,
        log=lambda _m: None,
        consume=True,
        poll_sec=0.01,
        procs=1,
        kl_mask=kl_mask[0:16],
        valid_mask=valid_mask[0:16],
        row0=0,
    )
    assert (wave0_dir / "manifest.json").is_file()

    # Final merge across [hout_wave_0, shards 4..7] with consume=True.
    out_fold = tmp_path / "fold" / "hout"
    merge_follow(
        [wave0_dir, *fold_shards[4:]],
        out_fold,
        ids,
        text,
        seed=seed,
        log=lambda _m: None,
        consume=True,
        poll_sec=0.01,
        procs=1,
        kl_mask=kl_mask,
        valid_mask=valid_mask,
        row0=0,
    )
    for pdir in (wave0_dir, *fold_shards[4:]):
        for fname in ("layer000.pt", "layer001.pt"):
            assert _is_stub(pdir / fname), f"expected consumed stub at {pdir / fname}"

    man_ref = json.loads((out_ref / "manifest.json").read_text(encoding="utf-8"))
    man_fold = json.loads((out_fold / "manifest.json").read_text(encoding="utf-8"))
    assert man_fold["files"] == man_ref["files"]
    assert man_fold["rows_sha256"] == man_ref["rows_sha256"]
    assert man_fold["kl_mask_sha256"] == man_ref["kl_mask_sha256"]
    assert man_fold["valid_mask_sha256"] == man_ref["valid_mask_sha256"]
    for fname in ("layer000.pt", "layer001.pt"):
        d_ref = torch.load(out_ref / fname, map_location="cpu")
        d_fold = torch.load(out_fold / fname, map_location="cpu")
        for k in d_ref["dense"]:
            assert torch.equal(d_fold["dense"][k], d_ref["dense"][k])
        if "experts" in d_ref:
            for k, v in d_ref["experts"].items():
                if isinstance(v, torch.Tensor):
                    assert torch.equal(d_fold["experts"][k], v)
                else:
                    assert d_fold["experts"][k] == v

    # Planted-fault control: wrong row0 slice must raise HoutError loudly.
    bad_dir = tmp_path / "bad_wave"
    raised = False
    try:
        merge(ref_shards[:4], bad_dir, ids[0:16], text, seed=seed, log=lambda _m: None, procs=1,
              kl_mask=kl_mask[0:16], valid_mask=valid_mask[0:16], row0=4)
    except HoutError:
        raised = True
    assert raised, "planted fault (mismatched row0=4) should have raised HoutError"


def test_run_parallel_shard_merge_folds_nonfinal_wave_and_resumes_in_place(tmp_path: Path):
    """Verify multi-wave hout orchestration:
    1) Resuming with wave-0 shards already completed folds wave 0 -> hout_wave_0
       with --follow --consume, deletes hout_shard_0..3 BEFORE wave 1 spawns,
       and runs wave 1 with concurrent --follow --consume (--merge-procs 1) on
       [hout_wave_0, hout_shard_4..7].
    2) Resuming when hout_wave_0 already exists skips wave 0 completely."""
    work = tmp_path / "r4.work"
    hout_out = work / "hout"
    work.mkdir(parents=True)

    # Pre-populate wave 0 shards (0..3) with valid manifests (exact r4 resume state).
    w0_ranges = [(0, 27), (27, 54), (54, 81), (81, 108)]
    w1_ranges = [(108, 135), (135, 162), (162, 189), (189, 217)]
    for idx, (r0, r1) in enumerate(w0_ranges):
        sdir = work / f"hout_shard_{idx}"
        sdir.mkdir(parents=True)
        (sdir / "manifest.json").write_text(json.dumps({"row0": r0, "rows": r1 - r0, "files": {"layer000.pt": "a"}}), encoding="utf-8")

    def _mk_stage() -> dict:
        w0 = [{"gpu": str(i), "row_range": f"{r0}:{r1}", "out": str(work / f"hout_shard_{i}"), "wave": 0,
               "argv": ["--out", str(work / f"hout_shard_{i}"), "--row-range", f"{r0}:{r1}"]}
              for i, (r0, r1) in enumerate(w0_ranges)]
        w1 = [{"gpu": str(i), "row_range": f"{r0}:{r1}", "out": str(work / f"hout_shard_{4 + i}"), "wave": 1,
               "argv": ["--out", str(work / f"hout_shard_{4 + i}"), "--row-range", f"{r0}:{r1}"]}
              for i, (r0, r1) in enumerate(w1_ranges)]
        all_dirs = [sh["out"] for sh in (*w0, *w1)]
        return {
            "name": "hout",
            "module": "fitq.convert.hout",
            "multi_gpu": {
                "mode": "row_range_merge",
                "waves": [w0, w1],
                "shards": [*w0, *w1],
                "merge_argv": ["--model", "/m", "--out", str(hout_out), "--rows", "217", "--merge", *all_dirs],
            },
        }

    events: list[tuple[str, list[str]]] = []
    w0_deleted_before_w1 = []

    class _FakeProc:
        def __init__(self, argv: list[str]):
            self.argv = argv

        def wait(self) -> int:
            return 0

    def _write_out_manifest(argv: list[str]) -> None:
        out_p = Path(argv[argv.index("--out") + 1])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "layer000.pt").write_bytes(b"ok")
        (out_p / "manifest.json").write_text(json.dumps({"files": {"layer000.pt": "b"}, "rows": 108}), encoding="utf-8")

    def fake_run(_mod: str, argv: list[str], extra_env=None) -> int:
        events.append(("run", list(argv)))
        _write_out_manifest(argv)
        return 0

    def fake_spawn(_mod: str, argv: list[str], extra_env=None):
        events.append(("spawn", list(argv)))
        if "--merge" not in argv:
            # Wave 1 shard spawn: verify wave 0 shard dirs were ALREADY deleted!
            w0_deleted_before_w1.append(all(not (work / f"hout_shard_{i}").exists() for i in range(4)))
        _write_out_manifest(argv)
        return _FakeProc(list(argv))

    rc = run_parallel_shard_merge(
        _mk_stage(),
        keep_work=False,
        run_stage_fn=fake_run,
        spawn_stage_fn=fake_spawn,
        terminate_procs_fn=lambda _ps: None,
    )
    assert rc == 0
    assert w0_deleted_before_w1 == [True, True, True, True]
    # First event must be the idle wave-0 fold with --row-range 0:108, --follow, --consume, --merge-procs 2.
    assert events[0][0] == "run"
    fold_av = events[0][1]
    assert "--follow" in fold_av and "--consume" in fold_av
    assert fold_av[fold_av.index("--row-range") + 1] == "0:108"
    assert fold_av[fold_av.index("--merge-procs") + 1] == "2"
    assert fold_av[fold_av.index("--out") + 1] == str(work / "hout_wave_0")
    # Last spawn must be final-wave follow_proc on [hout_wave_0, hout_shard_4..7] with --merge-procs 1.
    final_follow_av = events[-1][1]
    assert "--follow" in final_follow_av and "--consume" in final_follow_av
    assert final_follow_av[final_follow_av.index("--merge-procs") + 1] == "1"
    m0 = final_follow_av.index("--merge") + 1
    assert final_follow_av[m0 : m0 + 5] == [
        str(work / "hout_wave_0"),
        *(str(work / f"hout_shard_{4 + i}") for i in range(4)),
    ]
    # Final cleanup must have removed hout_wave_0 and all hout_shard_* dirs while keeping hout/.
    assert (hout_out / "manifest.json").is_file()
    assert not (work / "hout_wave_0").exists()
    assert all(not (work / f"hout_shard_{i}").exists() for i in range(8))

    # Case B: Resume when hout_wave_0 already exists (wave 0 must be skipped without folding again).
    (work / "hout_wave_0").mkdir(parents=True)
    (work / "hout_wave_0" / "layer000.pt").write_bytes(b"ok")
    (work / "hout_wave_0" / "manifest.json").write_text(json.dumps({"files": {"layer000.pt": "c"}, "rows": 108}), encoding="utf-8")
    events.clear()
    rc2 = run_parallel_shard_merge(
        _mk_stage(),
        keep_work=False,
        run_stage_fn=fake_run,
        spawn_stage_fn=fake_spawn,
        terminate_procs_fn=lambda _ps: None,
    )
    assert rc2 == 0
    assert all(ev[0] == "spawn" for ev in events), f"expected wave 0 skip (no run), got {events}"

    # Case C: Mismatched or missing-file existing hout_wave_0 manifest must raise BEFORE deleting shard dirs.
    for bad_man, create_file in (
        ({"files": {"layer000.pt": "c"}, "row0": 0, "rows": 54}, True),
        ({"files": {"layer000.pt": "c"}, "row0": 0, "rows": 108}, False),
    ):
        (work / "hout_wave_0").mkdir(parents=True, exist_ok=True)
        lf = work / "hout_wave_0" / "layer000.pt"
        if create_file:
            lf.write_bytes(b"ok")
        elif lf.exists():
            lf.unlink()
        (work / "hout_wave_0" / "manifest.json").write_text(json.dumps(bad_man), encoding="utf-8")
        (work / "hout_shard_0").mkdir(parents=True, exist_ok=True)
        raised_mismatch = False
        try:
            run_parallel_shard_merge(
                _mk_stage(),
                keep_work=False,
                run_stage_fn=fake_run,
                spawn_stage_fn=fake_spawn,
                terminate_procs_fn=lambda _ps: None,
            )
        except ValueError:
            raised_mismatch = True
        assert raised_mismatch, f"invalid hout_wave_0 manifest ({bad_man}, file={create_file}) must fail loudly"
        assert (work / "hout_shard_0").is_dir(), "invalid wave manifest must not delete existing shards"


def test_three_wave_prefix_carry_preserves_fp32_sum_order_and_guards_overlap(tmp_path: Path):
    """3+ wave prefix-carry folding must match flat left-to-right FP32 summation bit-for-bit,
    resume cleanly after hout_wave_0 is pruned, reject overlapping inputs before stubbing,
    and reject inconsistent manifest seconds types."""
    from fitq.convert.hout_plan import _merge_seconds

    g = torch.Generator().manual_seed(314)
    total_rows, seq_len = 12, 4
    ids = torch.randint(0, 100, (total_rows, seq_len), generator=g, dtype=torch.int32)
    kl_mask = torch.ones((total_rows, seq_len), dtype=torch.bool)
    vm = torch.ones((total_rows, seq_len), dtype=torch.bool)
    text = {"text_id": "unit3", "ids_sha256": ids_sha256(ids), "rows": total_rows, "base_ids_sha256": ids_sha256(ids)}
    # Order-sensitive FP32 values: (((16777216 + 0) + 1) + 1) + 0 + 0 == 16777216.0,
    # whereas independent wave-1 fold (1 + 1 = 2) + 16777216 gives 16777218.0!
    vals = [16777216.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    ranges = [(i * 2, (i + 1) * 2) for i in range(6)]
    ref_shards, fold_shards = [], []
    for i, ((r0, r1), v) in enumerate(zip(ranges, vals)):
        payload = {"layer000.pt": {"dense": {"wq": torch.full((2, 2), v, dtype=torch.float32)}}}
        for root, bucket in ((tmp_path / "ref3", ref_shards), (tmp_path / "fold3", fold_shards)):
            sdir = root / f"hout_shard_{i}"
            _write_fake_shard(
                sdir, ids_slice=ids[r0:r1], kl_slice=kl_mask[r0:r1], vm_slice=vm[r0:r1],
                row0=r0, text=text, seed=0, layer_payloads=payload,
            )
            bucket.append(sdir)

    out_ref = tmp_path / "ref3" / "hout"
    merge(ref_shards, out_ref, ids, text, seed=0, log=lambda _m: None, procs=1, kl_mask=kl_mask, valid_mask=vm)

    # Prefix-carry fold: wave 0 -> hout_wave_0 (0:4), wave 1 -> hout_wave_1 ([hout_wave_0, s2, s3], 0:8), final -> hout.
    w0 = tmp_path / "fold3" / "hout_wave_0"
    merge_follow(fold_shards[:2], w0, ids[0:4], text, seed=0, log=lambda _m: None, consume=True, poll_sec=0.01, procs=1,
                 kl_mask=kl_mask[0:4], valid_mask=vm[0:4], row0=0)
    w1 = tmp_path / "fold3" / "hout_wave_1"
    merge_follow([w0, *fold_shards[2:4]], w1, ids[0:8], text, seed=0, log=lambda _m: None, consume=True, poll_sec=0.01, procs=1,
                 kl_mask=kl_mask[0:8], valid_mask=vm[0:8], row0=0)
    out_fold = tmp_path / "fold3" / "hout"
    merge_follow([w1, *fold_shards[4:6]], out_fold, ids, text, seed=0, log=lambda _m: None, consume=True, poll_sec=0.01, procs=1,
                 kl_mask=kl_mask, valid_mask=vm, row0=0)

    t_ref = torch.load(out_ref / "layer000.pt", map_location="cpu")["dense"]["wq"]
    t_fold = torch.load(out_fold / "layer000.pt", map_location="cpu")["dense"]["wq"]
    assert float(t_ref[0, 0]) == 16777216.0
    assert torch.equal(t_fold, t_ref), f"3-wave prefix fold diverged: {t_fold} != {t_ref}"

    # Verify orchestrator wires prefix-carry inputs [hout_wave_0, s2, s3] and resumes cleanly when hout_wave_0 is gone.
    work3 = tmp_path / "orch3"
    waves3 = [
        [{"gpu": str(j), "row_range": f"{(2 * w + j) * 2}:{(2 * w + j + 1) * 2}",
          "out": str(work3 / f"hout_shard_{2 * w + j}"), "wave": w,
          "argv": ["--out", str(work3 / f"hout_shard_{2 * w + j}")]}
         for j in range(2)]
        for w in range(3)
    ]
    stage3 = {
        "name": "hout", "module": "fitq.convert.hout",
        "multi_gpu": {
            "mode": "row_range_merge", "waves": waves3, "shards": [sh for ws in waves3 for sh in ws],
            "merge_argv": ["--model", "/m", "--out", str(work3 / "hout"), "--rows", "12",
                           "--merge", *(sh["out"] for ws in waves3 for sh in ws)],
        },
    }
    merge_calls: list[list[str]] = []

    class _P3:
        def wait(self) -> int:
            return 0

    def _mk_man(argv: list[str]) -> None:
        out_p = Path(argv[argv.index("--out") + 1])
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "layer000.pt").write_bytes(b"ok")
        rr = argv[argv.index("--row-range") + 1] if "--row-range" in argv else "0:12"
        a_i, b_i = (int(x) for x in rr.split(":", 1))
        (out_p / "manifest.json").write_text(json.dumps({"row0": a_i, "rows": b_i - a_i, "files": {"layer000.pt": "x"}}), encoding="utf-8")

    def _spawn3(_mod, argv, extra_env=None):
        if "--merge" in argv:
            merge_calls.append(list(argv))
        _mk_man(argv)
        return _P3()

    rc3 = run_parallel_shard_merge(stage3, keep_work=False, run_stage_fn=lambda _m, av, extra_env=None: (_mk_man(av), 0)[1],
                                   spawn_stage_fn=_spawn3, terminate_procs_fn=lambda _ps: None)
    assert rc3 == 0 and len(merge_calls) == 3
    m1 = merge_calls[1].index("--merge") + 1
    assert merge_calls[1][m1 : m1 + 3] == [str(work3 / "hout_wave_0"), str(work3 / "hout_shard_2"), str(work3 / "hout_shard_3")]
    assert merge_calls[1][merge_calls[1].index("--row-range") + 1] == "0:8"
    assert not (work3 / "hout_wave_0").exists() and not (work3 / "hout_wave_1").exists()

    # Resume when only hout_wave_1 (0:8) exists (hout_wave_0 already pruned): must skip waves 0 & 1 and run only wave 2.
    (work3 / "hout_wave_1").mkdir(parents=True, exist_ok=True)
    (work3 / "hout_wave_1" / "layer000.pt").write_bytes(b"ok")
    (work3 / "hout_wave_1" / "manifest.json").write_text(json.dumps({"row0": 0, "rows": 8, "files": {"layer000.pt": "x"}}), encoding="utf-8")
    merge_calls.clear()
    rc3_res = run_parallel_shard_merge(stage3, keep_work=False, run_stage_fn=lambda _m, av, extra_env=None: (_mk_man(av), 0)[1],
                                       spawn_stage_fn=_spawn3, terminate_procs_fn=lambda _ps: None)
    assert rc3_res == 0 and len(merge_calls) == 1
    m_res = merge_calls[0].index("--merge") + 1
    assert merge_calls[0][m_res : m_res + 3] == [str(work3 / "hout_wave_1"), str(work3 / "hout_shard_4"), str(work3 / "hout_shard_5")]

    # Overlapping inputs in merge_follow(consume=True) must raise HoutError BEFORE stubbing input files (finished + live).
    ov_out = tmp_path / "ov_out"
    raised_ov = False
    try:
        merge_follow([ref_shards[0], ref_shards[0]], ov_out, ids[0:4], text, seed=0, log=lambda _m: None,
                     consume=True, poll_sec=0.01, procs=1, kl_mask=kl_mask[0:4], valid_mask=vm[0:4], row0=0)
    except HoutError:
        raised_ov = True
    assert raised_ov, "overlapping merge_follow inputs must raise HoutError"
    assert not _is_stub(ref_shards[0] / "layer000.pt"), "overlapping inputs must not be stubbed before validation"

    live_bad = tmp_path / "live_bad_shard"
    (live_bad / "work").mkdir(parents=True)
    sha_lb = atomic_hash_torch_save({"dense": {"wq": torch.ones((2, 2))}}, live_bad / "layer000.pt")
    (live_bad / "work" / "state.json").write_text(
        json.dumps({"sig": {"row0": 1, "rows": 2}, "files": {"layer000.pt": sha_lb}}), encoding="utf-8"
    )
    raised_live = False
    try:
        merge_follow([ref_shards[0], live_bad], tmp_path / "ov_live_out", ids[0:4], text, seed=0, log=lambda _m: None,
                     consume=True, poll_sec=0.01, procs=1, kl_mask=kl_mask[0:4], valid_mask=vm[0:4], row0=0)
    except HoutError:
        raised_live = True
    assert raised_live, "live overlapping work/state.json must raise HoutError before stubbing"
    assert not _is_stub(ref_shards[0] / "layer000.pt") and not _is_stub(live_bad / "layer000.pt")

    # Mixed or malformed seconds types must raise HoutError rather than silently falling back or raising TypeError.
    for bad_mans in (
        [{"seconds": {"fwd": [1.0]}}, {"seconds": 2.0}],
        [{"seconds": {"fwd": 1.0}}, {"seconds": {"fwd": [2.0]}}],
    ):
        raised_sec = False
        try:
            _merge_seconds(bad_mans)
        except HoutError:
            raised_sec = True
        assert raised_sec, f"malformed manifest seconds {bad_mans} must raise HoutError"


def test_sum_file_inplace_matches_same_and_mixed_dtype_promotion_and_verifies_sha(tmp_path: Path):
    """Streaming SHA-256 + in-place _sum_file must match out-of-place addition bit-for-bit
    on both same-dtype (FP32+FP32) and mixed-dtype (FP32+FP64) promotion, and reject bad SHA."""
    from fitq.convert.hout_plan import _sum_file

    a32 = torch.tensor([[1.25, -0.5], [3.0, 0.125]], dtype=torch.float32)
    b32 = torch.tensor([[0.75, 1.5], [-1.0, 2.0]], dtype=torch.float32)
    c64 = torch.tensor([[1e-9, -2e-9], [3e-9, 4e-9]], dtype=torch.float64)

    d0, d1, d2 = tmp_path / "s0", tmp_path / "s1", tmp_path / "s2"
    for d in (d0, d1, d2):
        d.mkdir()
    s0 = atomic_hash_torch_save({"dense": {"same": a32, "promo": a32.clone()}}, d0 / "layer000.pt")
    s1 = atomic_hash_torch_save({"dense": {"same": b32, "promo": c64}}, d1 / "layer000.pt")
    s2 = atomic_hash_torch_save({"dense": {"same": b32, "promo": b32}}, d2 / "layer000.pt")

    got = _sum_file("layer000.pt", [d0, d1, d2], [s0, s1, s2])
    assert got["dense"]["same"].dtype == torch.float32
    assert torch.equal(got["dense"]["same"], (a32 + b32) + b32)
    assert got["dense"]["promo"].dtype == torch.float64
    assert torch.equal(got["dense"]["promo"], (a32 + c64) + b32)

    # Planted-fault control: wrong expected SHA-256 must raise HoutError.
    raised_sha = False
    try:
        _sum_file("layer000.pt", [d0], ["0" * 64])
    except HoutError:
        raised_sha = True
    assert raised_sha, "mismatched SHA-256 must raise HoutError"

    # Regression check: hout.py FP64 fallback must clear segment layers before GPU H32/is_gram_psd.
    hout_src = (Path(__file__).resolve().parents[1] / "fitq" / "convert" / "hout.py").read_text(encoding="utf-8")
    idx_bwd = hout_src.index("_run_bwd_pass(fb_caps, write_gout=None, record_fins=False)")
    idx_clr = hout_src.index("lay.clear()", idx_bwd)
    idx_psd = hout_src.index("is_gram_psd(H32, tol=1e-3, symmetric=True)", idx_bwd)
    assert idx_bwd < idx_clr < idx_psd, "hout.py must release lay before running fallback is_gram_psd on GPU"
    assert ".pop(bn)).cpu()" not in hout_src[idx_bwd:idx_psd], "fallback H64 must not move to CPU before is_gram_psd"
