# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Focused CPU-only tests for locked work-dir ownership and foreign-host claim cleanup on quantize resume."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import pytest

from fitq import quantize as fq_quantize
from fitq.convert.runtime import workers as fq_workers


@pytest.mark.skipif(os.name != "posix", reason="POSIX flock semantics")
def test_clear_foreign_claims_removes_only_foreign_hosts_across_parts_and_capshard(tmp_path: Path):
    work = tmp_path / "run.work"
    parts = work / "layers" / "L003.parts"
    cap = work / "capshard" / "L014"
    parts.mkdir(parents=True)
    cap.mkdir(parents=True)

    me = platform.node()
    c_foreign_part = parts / "t0000.claim"
    c_foreign_cap = cap / "s001.claim"
    c_live_self = parts / "t0001.claim"
    c_dead_local = parts / "t0002.claim"
    c_malformed = cap / "s002.claim"

    c_foreign_part.write_text(json.dumps({"host": "50fd1e8f8327", "pid": 10559, "start": "45737651"}), encoding="utf-8")
    c_foreign_cap.write_text(json.dumps({"host": "old-pod-99", "pid": 77, "start": "1234"}), encoding="utf-8")
    c_live_self.write_text(json.dumps({"host": me, "pid": os.getpid(), "start": fq_workers.proc_start(os.getpid())}), encoding="utf-8")
    c_dead_local.write_text(json.dumps({"host": me, "pid": 99999999, "start": None}), encoding="utf-8")
    c_malformed.write_text("not-json", encoding="utf-8")

    # claim_owner() itself keeps multi-host NFS semantics untouched
    assert fq_workers.claim_owner(c_foreign_part) == "busy"
    assert fq_workers.claim_owner(c_foreign_cap) == "busy"

    removed = fq_workers.clear_foreign_claims(work)
    assert removed == [(c_foreign_part, "50fd1e8f8327"), (c_foreign_cap, "old-pod-99")]
    assert not c_foreign_part.exists()
    assert not c_foreign_cap.exists()
    # Same-host live, same-host stale (handled by task_status/claim_file), and malformed claims stay intact
    assert c_live_self.exists()
    assert c_dead_local.exists()
    assert c_malformed.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX flock semantics")
def test_work_dir_lock_mutual_exclusion_and_child_inheritance(tmp_path: Path):
    work = tmp_path / "locked.work"

    probe_code = (
        "import sys; from pathlib import Path; from fitq.quantize import _work_dir_lock, QuantizeError\n"
        "try:\n"
        "    with _work_dir_lock(Path(sys.argv[1])):\n"
        "        sys.exit(0)\n"
        "except QuantizeError:\n"
        "    sys.exit(42)\n"
    )

    child = None
    with fq_quantize._work_dir_lock(work) as lock_fd:
        assert lock_fd is not None
        # Concurrent locker in another process is rejected immediately
        res = subprocess.run([sys.executable, "-c", probe_code, str(work)], check=False)
        assert res.returncode == 42

        # Spawn a detached child inheriting lock_fd (mirrors spawn_stage(..., start_new_session=True, pass_fds=(lock_fd,)))
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            start_new_session=True,
            pass_fds=(lock_fd,),
        )

    # Parent closed lock_fd (close-only, no LOCK_UN), but surviving child still holds the lock!
    try:
        res_while_child = subprocess.run([sys.executable, "-c", probe_code, str(work)], check=False)
        assert res_while_child.returncode == 42
    finally:
        assert child is not None and child.stdin is not None
        child.stdin.close()
        child.wait(timeout=10)

    # Once child exits, lock is released and re-acquirable cleanly
    res_after = subprocess.run([sys.executable, "-c", probe_code, str(work)], check=False)
    assert res_after.returncode == 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX flock semantics")
def test_quantize_main_clears_foreign_claim_inherits_lock_and_stages_cleanup(tmp_path: Path, monkeypatch):
    work = tmp_path / "model.work"
    out = tmp_path / "model.out"
    model = tmp_path / "src_model"
    out.mkdir()
    model.mkdir()
    parts = work / "layers" / "L003.parts"
    parts.mkdir(parents=True)
    foreign = parts / "t0000.claim"
    foreign.write_text(json.dumps({"host": "50fd1e8f8327", "pid": 10559, "start": "45737651"}), encoding="utf-8")

    plan = {
        "format": "fitq-quantize-plan/2",
        "model": str(model),
        "model_settings": "generic",
        "work": str(work),
        "out": str(out),
        "gpus": [0],
        "keep_work": False,
        "stages": [
            {"name": "convert", "module": "fitq.convert.driver", "argv": ["--work", str(work)]},
            {"name": "verify", "module": "fitq.verify", "argv": [str(out)]},
        ],
    }
    args = types.SimpleNamespace(
        trust_remote_code=False, dry_run=False, model_settings=None,
        expert_source="auto", offload_experts="auto", pack_mode="single-doc",
        stream_wave_size="auto", clean_shard="auto", max_hours=None,
        hout_segment=None, text=None, hout=None, sensitivity=None, width_map=None, coverage=None,
    )
    seen: list[tuple[str, bool, tuple[int, ...]]] = []

    def _fake_run_stage(modname: str, argv: list[str], *, extra_env=None, pass_fds=()):
        seen.append((modname, foreign.exists(), tuple(pass_fds)))
        return 0

    monkeypatch.setattr(fq_quantize, "parser", lambda: types.SimpleNamespace(parse_args=lambda _a: args))
    monkeypatch.setattr(fq_quantize, "_build_plan_with_automap", lambda _a: (plan, None))
    monkeypatch.setattr(fq_quantize, "_preflight_checks", lambda _p, _a: None)
    monkeypatch.setattr(fq_quantize, "_query_nvidia_smi_gpus", lambda: {})
    monkeypatch.setattr(fq_quantize, "_run_stage_subprocess", _fake_run_stage)
    monkeypatch.setattr(fq_quantize.automap, "inspect_model", lambda *_a, **_k: {})

    # --dry-run must NOT touch claims or create lock/state
    args.dry_run = True
    assert fq_quantize.main([]) == 0
    assert foreign.exists()
    assert not (work / ".quantize.lock").exists()

    # Real run clears foreign claim before convert, passes lock_fd, and atomically cleans work_dir after verify
    args.dry_run = False
    assert fq_quantize.main([]) == 0
    assert len(seen) == 2
    assert seen[0][0] == "fitq.convert.driver"
    assert seen[0][1] is False          # foreign claim already cleared before convert launched
    assert len(seen[0][2]) == 1         # lock_fd inherited by convert
    assert seen[1][0] == "fitq.verify"
    assert seen[1][2] == ()             # verify does not need lock_fd
    assert not work.exists()
    assert not list(tmp_path.glob(".model.work.cleanup.*"))
