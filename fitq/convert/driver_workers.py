# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU chunk store, dense/capture shard coordinators, and worker loop for ``fitq.convert.driver``."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from fitq.convert.capture import ExpertRecorder, HessianHooks, UpstreamTap, load_calls, spill_dir
from fitq.convert.cli_args import _mtp_ctx
from fitq.convert.enc import pmvit
from fitq.convert.layer import (
    assemble_dense_tasks,
    plan_dense_tasks,
    plan_expert_tap_chunks,
    round_dense,
    round_experts,
    shared_down_hout_from_dense,
)
from fitq.convert.runner import free_cuda_mem
from fitq.convert.runtime import capshard, prof
from fitq.convert.runtime.atomic import atomic_torch_save, atomic_write_json
from fitq.convert.runtime.streamio import stream_reader, stream_writer
from fitq.convert.runtime.workers import (
    WORKER_EXIT_PHASES,
    TaskStatus,
    claim_file,
    claim_owner,
    is_claimable,
    load_dense_task,
    pid_alive,
    save_part,
    task_status,
)
from fitq.convert.sources import InputError


class Pending(Exception):
    """Expert chunks of a layer are still with card workers (the lead goes on with the next layer)."""


class ChunkStore:
    """Resumable per-step part store (``<work>/layers/<name>.parts/<key>.pt`` + encoder counts)."""

    def __init__(
        self, name: str, *, work: Path, budget_min: float | None = None,
        t0: float = 0.0, log: Callable[[str], None] = print, on_active: Callable[[], None] | None = None,
    ):
        self.dir = work / "layers" / f"{name}.parts"
        self.dir.mkdir(exist_ok=True)
        self.budget_min, self.t0, self.log, self._on_active = budget_min, t0, log, on_active
        self.secs: list[float] = []
        self.t, self.c0 = time.time(), None

    def load(self, key: str):
        p = self.dir / f"{key}.pt"
        return torch.load(p, weights_only=False) if p.exists() else None

    def before(self) -> None:
        if self.budget_min and self.secs and (time.time() - self.t0 + max(self.secs)) / 60 > self.budget_min:
            self.log(f"budget: stopping inside a step before its part {len(self.secs) + 1} of this run (parts saved, rerun to resume)")
            sys.exit(3)
        self.t = time.time()
        self.c0 = dict(pmvit.COUNTS)

    def _write_part(self, key: str, obj, enc: dict) -> None:
        atomic_write_json(self.dir / f"{key}.enc.json", enc)
        got = save_part(self.dir / f"{key}.pt", obj)
        if got == "conflict":
            self.log(f"  WARNING {self.dir.name}/{key}: saved first by another process with different bytes; the first "
                     f"copy stays ({key}.pt.conflict.json)")
        elif got == "same":
            self.log(f"  {self.dir.name}/{key}: saved first by another process, same bytes (this copy dropped)")

    def save(self, key: str, obj) -> None:
        c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
        enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
        self._write_part(key, obj, enc)
        self.secs.append(time.time() - self.t)
        self.c0 = None
        if self._on_active is not None:
            self._on_active()

    def save_batch(self, items: list[tuple[str, object]]) -> None:
        """Save multiple sub-chunks rounded in one merged batch, attributing encoder counts once."""
        if not items:
            return
        c0 = self.c0 if self.c0 is not None else dict(pmvit.COUNTS)
        tot_enc = {k: pmvit.COUNTS[k] - c0[k] for k in pmvit.COUNTS}
        zero_enc = {k: 0 for k in pmvit.COUNTS}
        per_sec = (time.time() - self.t) / len(items)
        for idx, (key, obj) in enumerate(items):
            self._write_part(key, obj, tot_enc if idx == 0 else zero_enc)
            self.secs.append(per_sec)
        self.c0 = None
        if self._on_active is not None:
            self._on_active()


class SharedChunkStore(ChunkStore):
    """Multi-GPU ``ChunkStore`` coordinating claims across lead and ``--worker`` processes."""

    def __init__(self, name: str, lead: bool, defer: bool = False, **kwargs):
        super().__init__(name, **kwargs)
        self.lead, self.defer = lead, defer
        self.gate = None
        self._poll_backoff = 0.1

    def load(self, key: str):
        if self.lead:
            return super().load(key)
        return {"records": [], "stats": {}, "orig": {}} if (self.dir / f"{key}.pt").exists() else None

    def _owner(self, p: Path):
        return claim_owner(p)

    def claim(self, tag: str) -> bool:
        if self.gate is not None and not self.gate():
            return False
        got = claim_file(self.dir / f"{tag}.claim")
        if got and self._on_active is not None:
            self._on_active()
        return got

    def poll(self, tag: str, keys: list) -> tuple[str, list | None]:
        if not self.lead:
            return ("done", [])
        st_t = task_status(self.dir / f"{tag}.claim", [self.dir / f"{k}.pt" for k in keys])
        if st_t == TaskStatus.DONE:
            self._poll_backoff = 0.1
            return ("done", [super(SharedChunkStore, self).load(k) for k in keys])
        if st_t in (TaskStatus.OPEN, TaskStatus.CLAIMED_SELF, TaskStatus.STALE) and self.claim(tag):
            self._poll_backoff = 0.1
            self.log(f"  {self.dir.name}: chunk {tag} taken over (its card worker stopped)")
            return ("taken_over", None)
        return ("pending", None)

    def wait_tick(self, tag: str, keys: list, poll_sec: float | None = None, block: bool = False) -> None:
        if not self.lead:
            return
        if self.defer and not block:
            raise Pending(self.dir.name)
        if self.budget_min and (time.time() - self.t0) / 60 > self.budget_min:
            self.log("budget: stopping while waiting for card workers (parts saved, rerun to resume)")
            sys.exit(3)
        if poll_sec is None:
            sec = self._poll_backoff
            self._poll_backoff = min(1.0, self._poll_backoff * 2.0)
        else:
            sec = poll_sec
        time.sleep(sec)

    def wait(self, tag: str, keys: list, poll_sec: float | None = None, block: bool = False):
        if not self.lead:
            return []
        self._poll_backoff = 0.1
        while True:
            status, got = self.poll(tag, keys)
            if status == "done":
                return got
            if status == "taken_over":
                return None
            self.wait_tick(tag, keys, poll_sec=poll_sec, block=block)


def enc_total(work: Path, name: str, log: Callable[[str], None] = print) -> dict:
    """Sum encoder counts across saved parts ``<name>.parts/*.enc.json`` -> ``layers/<name>.enc.json``."""
    d = work / "layers" / f"{name}.parts"
    cached = work / "layers" / f"{name}.enc.json"
    pts = sorted(d.glob("*.pt")) if d.exists() else []
    if not pts and cached.is_file():
        return json.loads(cached.read_text())
    tot = {k: 0 for k in pmvit.COUNTS} | {"parts_uncounted": 0}
    for p in pts:
        j = p.with_name(p.name[:-3] + ".enc.json")
        if j.exists():
            for k, v in json.loads(j.read_text()).items():
                tot[k] = tot.get(k, 0) + v
        else:
            tot["parts_uncounted"] += 1
    atomic_write_json(cached, tot)
    frac = tot["trunc_reruns"] / tot["seqs"] if tot["seqs"] else 0.0
    log(f"{name}: encoder {tot['seqs']} sequences, {tot['trunc_reruns']} truncation re-runs ({100 * frac:.4f} %)"
        + (f", {tot['parts_uncounted']} parts uncounted" if tot["parts_uncounted"] else ""))
    return tot


def save_calls_file(calls, cp: Path, capture_spill: bool) -> int:
    """Atomically persist recorded expert calls (spilled index or in-memory torch object) and return byte size."""
    cp.parent.mkdir(parents=True, exist_ok=True)
    _ps = prof.start("capture.save_calls")
    try:
        if capture_spill:
            calls.write_index(cp)
            return sum(s["bytes"] for s in calls.shards)
        atomic_torch_save(calls, cp)
        return cp.stat().st_size
    finally:
        prof.stop(_ps)


def load_dense_shard_inputs(dcap: Path, man: dict, task: dict) -> tuple[dict, dict | None]:
    """Load only the H / up / H_out tensors needed by one dense shard task."""
    meta_h = man["hres_meta"]
    hres_sub: dict = {"leader": dict(meta_h["leader"]), "n": dict(meta_h["n"]), "H": {}}
    if meta_h.get("n_tok") is not None:
        hres_sub["n_tok"] = meta_h["n_tok"]
    up_sub = {}
    for ld in task["leaders"]:
        ldata = torch.load(dcap / man["leader_files"][ld], map_location="cpu", weights_only=False)
        hres_sub["H"][ld] = ldata["H"]
        if ldata.get("up") is not None:
            up_sub[ld] = ldata["up"]
    if up_sub:
        hres_sub["up"] = up_sub
    hout_sub = (torch.load(dcap / task["hout_file"], map_location="cpu", weights_only=False)
                if task.get("hout_file") else None)
    return hres_sub, hout_sub


def post_dense_shards(
    layer, l: int, pfx: str, hres: dict, hd, c, store, *, capd: Path, sig: str, log: Callable[[str], None],
    only: set | None = None, stage: int = 0,
) -> tuple[dict, dict, dict, Path, list]:
    """Plan and atomically write per-leader / per-task dense shard inputs + manifest for layer ``l``."""
    plan = plan_dense_tasks(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only, stage=stage)
    tasks = plan["tasks"]
    dcap = capd / f"L{l:03d}.dshards"
    dcap.mkdir(parents=True, exist_ok=True)
    todo_tasks = [t for t in tasks if not (store.dir / f"{t['tag']}.pt").exists()]
    leader_files: dict[str, str] = {}
    man_tasks: list[dict] = []
    if todo_tasks:
        for li, ld in enumerate(sorted({ld for t in todo_tasks for ld in t["leaders"]})):
            lf = f"s{stage:02d}_leader_{li:04d}.pt"
            lp = dcap / lf
            if not lp.exists():
                lobj = {"H": hres["H"][ld].cpu(),
                        "up": ({k: v.cpu() for k, v in hres["up"][ld].items()}
                               if ("up" in hres and ld in hres["up"]) else None)}
                atomic_torch_save(lobj, lp)
            leader_files[ld] = lf
        for t in tasks:
            hf = None
            if t["two"] and not (store.dir / f"{t['tag']}.pt").exists():
                hf = f"{t['tag']}_hout.pt"
                hp = dcap / hf
                if not hp.exists():
                    atomic_torch_save({n: hd[n].cpu() for n in t["names"] if hd and n in hd}, hp)
            man_tasks.append({"tag": t["tag"], "names": t["names"], "leaders": t["leaders"],
                              "numel": t["numel"], "hout_file": hf})
    else:
        man_tasks = [{"tag": t["tag"], "names": t["names"], "leaders": t["leaders"],
                      "numel": t["numel"], "hout_file": None} for t in tasks]
    man = {
        "sig": sig, "layer": l, "stage": stage, "order": list(plan["order"]), "pstats_exact": plan["pstats_exact"],
        "hres_meta": {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "n_tok": hres.get("n_tok")},
        "leader_files": leader_files, "tasks": man_tasks,
    }
    mp = dcap / f"manifest_{stage:02d}.json"
    if todo_tasks or not mp.exists():
        atomic_write_json(mp, man)
    return plan, man, leader_files, dcap, todo_tasks


def dense_stage_sharded(
    layer, l: int, pfx: str, hres: dict, hd, c, store, *, capd: Path, sig: str, log: Callable[[str], None],
    only: set | None = None, stage: int = 0,
) -> tuple[list, dict, dict]:
    """Run one independent dense stage across lead + ``--worker`` GPUs (bit-exact vs 1-GPU)."""
    plan = plan_dense_tasks(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only, stage=stage)
    tasks = plan["tasks"]
    if not tasks:
        return [], dict(plan["pstats_exact"]), {}
    if store is None or getattr(store, "claim", None) is None or len(tasks) <= 1:
        if store is not None and len(tasks) == 1:
            tag = tasks[0]["tag"]
            saved = store.load(tag)
            if saved is None:
                store.before()
                r, s, o = round_dense(layer, l, pfx, f"L{l}", hres, hd or None,
                                      dataclasses.replace(c, signs_done=set()), log, only=set(tasks[0]["names"]))
                saved = {"records": r, "stats": s, "orig": o}
                store.save(tag, saved)
            return assemble_dense_tasks(plan["order"], [saved], pfx, c, plan["pstats_exact"])
        return round_dense(layer, l, pfx, f"L{l}", hres, hd or None, c, log, only=only)

    plan, man, leader_files, dcap, todo_tasks = post_dense_shards(
        layer, l, pfx, hres, hd, c, store, capd=capd, sig=sig, log=log, only=only, stage=stage
    )
    t_log = (lambda msg: None if msg.startswith("  would protect ") else log(msg))

    def _run_lead_task(mt: dict) -> dict:
        hres_sub = {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "H": {ld: hres["H"][ld] for ld in mt["leaders"]}}
        if "n_tok" in hres:
            hres_sub["n_tok"] = hres["n_tok"]
        if "up" in hres:
            up_sub = {ld: hres["up"][ld] for ld in mt["leaders"] if ld in hres["up"]}
            if up_sub:
                hres_sub["up"] = up_sub
        hout_sub = ({n: hd[n] for n in mt["names"] if n in hd} if hd is not None else None)
        store.before()
        r, s, o = round_dense(layer, l, pfx, f"L{l}", hres_sub, hout_sub,
                              dataclasses.replace(c, signs_done=set()), t_log, only=set(mt["names"]))
        saved_t = {"records": r, "stats": s, "orig": o}
        store.save(mt["tag"], saved_t)
        return saved_t

    parts_by_tag: dict[str, dict] = {}
    deferred: list[dict] = []
    try:
        for mt in man["tasks"]:
            tag = mt["tag"]
            saved = store.load(tag)
            if saved is not None:
                parts_by_tag[tag] = saved
            elif store.claim(tag) and store.load(tag) is None:
                parts_by_tag[tag] = _run_lead_task(mt)
            else:
                deferred.append(mt)
        for mt in deferred:
            got_list = store.wait(mt["tag"], [mt["tag"]], poll_sec=1.0, block=True)
            parts_by_tag[mt["tag"]] = _run_lead_task(mt) if got_list is None else got_list[0]
    finally:
        if todo_tasks:
            (dcap / f"manifest_{stage:02d}.json").unlink(missing_ok=True)
            for lf in leader_files.values():
                (dcap / lf).unlink(missing_ok=True)
            for mt in man["tasks"]:
                if mt.get("hout_file"):
                    (dcap / mt["hout_file"]).unlink(missing_ok=True)
    return assemble_dense_tasks(plan["order"], [parts_by_tag[t["tag"]] for t in tasks], pfx, c, plan["pstats_exact"])


class CaptureShardCoordinator:
    """Multi-GPU ``--capture-shards K > 1`` coordinator for forward capture and ``comp_advance`` slices."""

    def __init__(
        self, *, a, arch, dev: str, work: Path, tdir: Path, capd: Path, sig: str, todo: set[int],
        streams: dict, emb_q: dict, up_on: bool, t0: float, log: Callable[[str], None],
        worker_active: Callable[[], None], comp_input: Callable, comp_advance_rows: Callable,
        apply_layer_dense_records: Callable, upstream_report: Callable, resolve_cover_stop_at: Callable,
    ):
        self.a, self.arch, self.dev = a, arch, dev
        self.work, self.capd, self.sig, self.todo = work, capd, sig, todo
        self.streams, self.emb_q, self.up_on = streams, emb_q, up_on
        self.t0, self.log, self.worker_active = t0, log, worker_active
        self.comp_input, self.comp_advance_rows = comp_input, comp_advance_rows
        self.apply_layer_dense_records, self.upstream_report = apply_layer_dense_records, upstream_report
        self.resolve_cover_stop_at = resolve_cover_stop_at
        self.enabled, self.shard_root = a.capture_shards > 1, tdir / "capshard"
        self._active_accum_dirs: set[Path] = set()

    @staticmethod
    def _drop_accum_dir(d: Path) -> None:
        capshard.cleanup_accum(d)
        shutil.rmtree(d, ignore_errors=True)

    def cleanup_active_accums(self) -> None:
        for ad in list(self._active_accum_dirs):
            self._drop_accum_dir(ad)
            self._active_accum_dirs.discard(ad)

    def card_lock(self):
        if not self.dev.startswith("cuda"):
            return contextlib.nullcontext()
        import fcntl
        self.shard_root.mkdir(parents=True, exist_ok=True)
        f = open(self.shard_root / f"card.{torch.cuda.get_device_properties(torch.device(self.dev)).uuid}.lock", "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            return None
        return f

    def _take_shard_slice(self, d: Path, k: int, done_fn: Callable[[Path, int], Path], run: Callable[[int], None],
                          plan: dict | None = None) -> bool:
        if not d.is_dir() or (plan is not None and capshard.read_plan(d) != plan):
            return False
        open_ = [j for j in range(k) if is_claimable(d / f"s{j:03d}.claim", done_fn(d, j))]
        if not open_:
            return False
        lk = self.card_lock()
        if lk is None:
            return False
        with lk:
            for j in open_:
                if not d.is_dir() or (plan is not None and capshard.read_plan(d) != plan):
                    return False
                if (claim_file(d / f"s{j:03d}.claim") and not done_fn(d, j).exists()
                        and (plan is None or capshard.read_plan(d) == plan)):
                    self.worker_active()
                    run(j)
                    return True
        return False

    def prune_spill(self, l: int, used: set) -> None:
        capshard.prune_spill(self.capd, f"L{l:03d}", used, pid_alive)

    @torch.no_grad()
    def capture_slice(self, l: int, layer, ex, plan: dict, j: int, who: str) -> None:
        app_s = plan.get("app")
        ai_s = int(app_s) if app_s is not None else l
        app_kw_s = {"app": int(app_s)} if app_s is not None else {}
        t0, d, par, bs = time.time(), capshard.layer_dir(self.shard_root, l, app_s), plan["parity"], plan["calib_bs"]
        if ai_s > 0 and self.emb_q:
            self.emb_q.clear()
        hooks = HessianHooks(layer) if plan["stats"] else None
        with_up = bool(plan.get("up") and hooks is not None)
        utap: dict = {}
        sp = spill_dir(self.capd, f"L{l:03d}") if plan["spill"] and ex is not None else None
        recd = ExpertRecorder(ex, inputs=plan["inputs"], spill=sp) if ex is not None else None
        clog = capshard.CallLog(recd)
        _ps = prof.start("capture.slice")
        slice_ids = [self.streams[nm].ids[plan[nm][j][0]:plan[nm][j][1]]
                     for nm in ("base", "pool") if plan[nm][j][0] < plan[nm][j][1]]
        try:
            with self.arch.ple_cache([l], *slice_ids):
                for name in ("base", "pool"):
                    r0, r1 = plan[name][j]
                    if name == "pool":
                        if "t" in utap:
                            utap["t"].remove()
                        if hooks is not None:
                            hooks.remove()
                        if recd is not None:
                            recd.stop_at = plan["stop_at"]
                    if r0 == r1:
                        continue
                    st_s = self.streams[name]
                    up_this = with_up and name == "base"
                    src = stream_reader(st_s, par, bs, self.dev, rows=(r0, r1)) if ai_s > 0 else None
                    csrc = (stream_reader(self.streams["comp"], par, bs, self.dev, rows=(r0, r1), drop=False)
                            if (up_this and ai_s > 0) else None)
                    with (stream_writer(st_s, 1 - par, bs, self.dev, rows=(r0, r1)) as out,
                          (src or contextlib.nullcontext()), (csrc or contextlib.nullcontext())):
                        it = iter(src) if src is not None else None
                        cit = iter(csrc) if csrc is not None else None
                        for i in range(r0, r1, bs):
                            rows = slice(i, min(r1, i + bs))
                            vm_b = st_s.valid_mask[rows] if getattr(st_s, "valid_mask", None) is not None else None
                            x, hx = (next(it)[2:] if it is not None else (self.arch.embed(st_s.ids[rows]), None))
                            if hooks is not None:
                                hooks.valid_mask = vm_b
                                hooks.reset_call()
                            if recd is not None:
                                recd.valid_mask = vm_b
                            clog.before()
                            tap = utap.get("t")
                            if up_this and tap is not None:
                                tap.valid_mask = vm_b
                                tap.first()
                            y = self.arch.run_layer(layer, l, x, st_s.ids[rows], **app_kw_s)
                            if up_this:
                                fwd = lambda h: self.arch.run_layer(layer, l, h, st_s.ids[rows], **app_kw_s)  # noqa: E731
                                xt = next(cit)[2] if cit is not None else self.comp_input(l, par, rows)
                                hooks.on = False
                                if recd is not None:
                                    recd.on = False
                                try:
                                    if tap is None:
                                        tap = utap["t"] = UpstreamTap(layer, dict(hooks.leader))
                                        tap.valid_mask = vm_b
                                        tap.pair(fwd, self.arch.embed(st_s.ids[rows]) if l == 0 else hx.to(self.dev), xt)
                                    else:
                                        tap.valid_mask = vm_b
                                        tap.second(fwd, xt)
                                finally:
                                    hooks.on = True
                                    if recd is not None:
                                        recd.on = True
                            clog.after(name)
                            out.put(i, y)
        finally:
            if "t" in utap:
                utap["t"].remove()
            if hooks is not None:
                hooks.remove()
            if recd is not None:
                recd.remove()
                if sp is not None:
                    recd.calls.flush(raise_on_error=False)
            prof.stop(_ps)
        if sp is not None:
            recd.calls.flush()
        if capshard.read_plan(d) != plan:
            if sp is not None:
                shutil.rmtree(sp, ignore_errors=True)
            self.log(f"{who}: L{l:03d} capture slice {j}: the plan changed meanwhile, dropped")
            return
        reduced = False
        if plan["stats"] and hooks is not None:
            try:
                reduced = capshard.reduce_slice_stats(d, plan, j, hooks, utap.get("t")) is not None
            except capshard.AccumCorruptError as e:
                capshard.mark_accum_corrupt(d, str(e))
                self.log(f"{who}: L{l:03d} capture slice {j}: shared accumulator corrupted by crashed worker ({e}); flagging reset")
                if who == "lead":
                    raise
                return
        if capshard.read_plan(d) != plan:
            if sp is not None:
                shutil.rmtree(sp, ignore_errors=True)
            self.log(f"{who}: L{l:03d} capture slice {j}: the plan epoch changed during reduction, dropped")
            return
        try:
            capshard.save_partial(d, j, capshard.partial(plan, j, hooks, recd, clog, sp, reduced=reduced, by=who,
                                                         host=platform.node(), pid=os.getpid(), sec=round(time.time() - t0, 1)))
        except FileNotFoundError:
            if capshard.read_plan(d) != plan:
                if sp is not None:
                    shutil.rmtree(sp, ignore_errors=True)
                self.log(f"{who}: L{l:03d} capture slice {j}: the plan directory was removed during save, dropped")
                return
            raise
        self.log(f"{who}: L{l:03d} capture slice {j}/{plan['k']}: base rows {plan['base'][j]}, pool rows "
                 f"{plan['pool'][j]} ({len(clog.ntok['pool'])} of {clog.batches['pool']} pool calls recorded) in "
                 f"{time.time() - t0:.0f}s")

    def sharded_capture(self, l: int, layer, ex, par: int, app: int | None = None):
        t0, ai_cur = time.time(), (int(app) if app is not None else l)
        for p in self.shard_root.glob("L[0-9]*") if self.shard_root.exists() else ():
            try:
                p_ord = int(p.name.split(".a", 1)[1].split(".", 1)[0]) if ".a" in p.name else int(p.name[1:].split(".", 1)[0])
            except ValueError:
                continue
            if p_ord < ai_cur:
                capshard.cleanup_accum(p)
                shutil.rmtree(p, ignore_errors=True)
        stop_at = (self.resolve_cover_stop_at(self.a.moe_cover_n, self.a.coverage, ex.gate_up_proj.shape[2])
                   if ex is not None and "pool" in self.streams else None)
        want_up = bool(self.up_on and self.a.upstream_stages == "layer" and l in self.todo
                       and not (self.work / "layers" / f"L{l:03d}.pt").exists())
        d = capshard.layer_dir(self.shard_root, l, app)
        self._active_accum_dirs.add(d)
        for attempt in range(2):
            plan = capshard.make_plan(l, par, self.a.capture_shards, self.a.calib_bs, self.streams["base"].N,
                                      self.streams["pool"].N if "pool" in self.streams else 0, l in self.todo,
                                      l in self.todo, bool(self.a.capture_spill and l in self.todo), stop_at,
                                      self.sig, up=want_up, app=app, epoch=attempt)
            kept = capshard.open_plan(d, plan)
            if self.a.record_to and l in self.todo:
                self.prune_spill(l, capshard.spill_dirs_used(d, plan) if kept else set())
            done0 = [j for j in range(plan["k"]) if capshard.part_path(d, j).exists()]
            if done0:
                self.log(f"layer {l}: capture slices {done0} kept from an earlier job (same plan)")
            corrupt_err = None
            while not all(capshard.part_path(d, j).exists() for j in range(plan["k"])):
                if capshard.read_accum_state(d) == capshard.AccumState.CORRUPT:
                    corrupt_err = "lock-verified dirty matrix accumulator"
                    break
                try:
                    if self._take_shard_slice(d, plan["k"], capshard.part_path,
                                              lambda j: self.capture_slice(l, layer, ex, plan, j, "lead"), plan=plan):
                        continue
                except capshard.AccumCorruptError as e:
                    corrupt_err = str(e)
                    break
                if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min:
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    self._active_accum_dirs.discard(d)
                    self.log("budget: stopping while waiting for capture slices (rerun to resume)")
                    sys.exit(3)
                time.sleep(0.5)
            if corrupt_err is not None:
                if attempt == 0:
                    self.log(f"layer {l}: shared Gram accumulator corrupted ({corrupt_err}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise RuntimeError(f"layer {l}: shared Gram accumulator corrupted twice ({corrupt_err}); aborting")
            t1 = time.time()
            _ps = prof.start("capture.merge")
            try:
                parts = capshard.load_partials(d, plan, None)
                if plan["stats"]:
                    need_reduced = [p for p in parts if plan["base"][int(p["slice"])][1] > plan["base"][int(p["slice"])][0]]
                    if need_reduced and all(p.get("reduced") for p in need_reduced):
                        hres = capshard.finalize_accum(d, plan, self.dev)
                    elif any(p.get("reduced") for p in parts):
                        raise capshard.AccumCorruptError(f"layer {l}: mixed reduced and unreduced non-empty capture partials")
                    else:
                        hsum = capshard.HessianSum()
                        for p in parts:
                            hsum.add(p)
                            p["H"] = None
                        hres = hsum.result(self.dev)
                        del hsum
                        capshard.cleanup_accum(d)
                else:
                    hres = None
                    capshard.cleanup_accum(d)
                self._active_accum_dirs.discard(d)
                break
            except capshard.AccumCorruptError as e:
                prof.stop(_ps)
                if attempt == 0:
                    self.log(f"layer {l}: shared Gram accumulator error ({e}); resetting layer capture cleanly")
                    capshard.cleanup_accum(d)
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                raise
        if hres is not None and "up" in hres:
            self.upstream_report(l, hres["up"], hres)
        recd = None
        if ex is not None:
            recd = capshard.merge_routing(parts, ex.gate_up_proj.shape[0], stop_at)
            calls = capshard.merge_calls(parts, recd.keep, self.capd)
            recd.calls = calls if calls is not None else []
            freed = capshard.drop_unkept(parts, recd.keep, self.capd)
            if self.a.record_to and l in self.todo:
                self.prune_spill(l, {p["calls"]["dir"] for p in parts if p["calls"] is not None and "dir" in p["calls"]})
            rec_pool = sum(len(p["pool_per_call"]) for p in parts)
            self.log(f"  layer {l}: pool calls taken {sum(recd.keep)} (serial rule) of {rec_pool} recorded by the slices "
                     f"of {sum(p['pool_calls'] for p in parts)}"
                     + (f"; {freed / 1e9:.2f} GB of surplus shards deleted" if freed else ""))
        prof.stop(_ps)
        by: dict[str, list[str]] = {}
        for p in parts:
            by.setdefault(f"{p['by']}:{p['pid']}", []).append(f"{p['slice']}:{p['sec']:.0f}s")
        self.log(f"layer {l}: captured in {self.a.capture_shards} slices in {t1 - t0:.0f}s, merged in {time.time() - t1:.1f}s "
                 f"({'; '.join(f'{k} {v}' for k, v in by.items())})")
        del parts
        return hres, recd

    @torch.no_grad()
    def comp_advance_slice(self, l: int, layer, cplan: dict, j: int, who: str) -> None:
        t0, cd = time.time(), capshard.comp_dir(self.shard_root, l)
        r0, r1 = cplan["rows"][j]
        _ps = prof.start("capture.comp_slice")
        try:
            self.comp_advance_rows(l, layer, cplan["parity"], (r0, r1))
        finally:
            prof.stop(_ps)
        if l == 0:
            self.emb_q.clear()
        if capshard.read_plan(cd) != cplan:
            return
        try:
            capshard.save_comp_done(cd, j, {"by": who, "host": platform.node(), "pid": os.getpid(),
                                            "slice": j, "sec": round(time.time() - t0, 1)})
        except FileNotFoundError:
            if capshard.read_plan(cd) != cplan:
                return
            raise
        self.log(f"{who}: L{l:03d} comp_advance slice {j}/{cplan['k']}: rows {[r0, r1]} in {time.time() - t0:.1f}s")

    def sharded_comp_advance(self, l: int, layer, par: int) -> None:
        t0 = time.time()
        cplan = capshard.make_comp_plan(l, par, self.a.capture_shards, self.a.calib_bs,
                                        self.streams["comp"].N, l in self.todo, self.sig)
        cd = capshard.comp_dir(self.shard_root, l)
        capshard.open_plan(cd, cplan)
        while not all(capshard.comp_done_path(cd, j).exists() for j in range(cplan["k"])):
            if self._take_shard_slice(cd, cplan["k"], capshard.comp_done_path,
                                      lambda j: self.comp_advance_slice(l, layer, cplan, j, "lead"), plan=cplan):
                continue
            if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min:
                self.log("budget: stopping while waiting for comp_advance slices (rerun to resume)")
                sys.exit(3)
            time.sleep(0.5)
        self.log(f"layer {l}: comp_advance in {self.a.capture_shards} slices in {time.time() - t0:.1f}s")

    def capture_work(self, clock, get_worker_layer: Callable[[int], object], clear_worker_layer: Callable[[], None],
                     who: str = "worker") -> bool:
        if not self.enabled or not self.shard_root.exists():
            return False
        for d in sorted(self.shard_root.glob("L[0-9]*")):
            plan = capshard.read_plan(d)
            if plan is None or plan.get("sig") != self.sig:
                continue
            fmt, l = plan.get("format"), int(plan["layer"])
            box: dict = {}
            if fmt == capshard.COMP_FORMAT:
                def run_c(j):
                    clear_worker_layer()
                    box["layer"] = self.arch.build_layer(l)
                    if plan.get("in_todo"):
                        self.apply_layer_dense_records(l, box["layer"])
                    with clock.phase("capture"):
                        self.comp_advance_slice(l, box["layer"], plan, j, who)
                got = self._take_shard_slice(d, plan["k"], capshard.comp_done_path, run_c, plan=plan)
            elif fmt == capshard.FORMAT:
                def run_s(j):
                    lyr = get_worker_layer(l) if self.a.worker else self.arch.build_layer(l)
                    if not self.a.worker:
                        box["layer"] = lyr
                    with clock.phase("capture"):
                        self.capture_slice(l, lyr, self.arch.experts(lyr), plan, j, who)
                got = self._take_shard_slice(d, plan["k"], capshard.part_path, run_s, plan=plan)
            else:
                continue
            if box:
                del box["layer"]
                free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
            if got:
                return True
        return False


class WorkerCoordinator:
    """Owns worker layer caching, ``work_layer``, ``work_dense_shards``, and the ``--worker`` main loop."""

    def __init__(
        self, *, a, arch, st, ctx, hsrc, dev: str, work: Path, tdir: Path, capd: Path, sig: str,
        todo: set[int], last_app: int, ends_too: bool, mtp_choice, head_choice, clock, t0: float,
        log: Callable[[str], None], worker_active: Callable[[], None], shared_store_cls: Callable,
        dense_part_fn: Callable, cap_coord: CaptureShardCoordinator,
        lead_gate_fn: Callable[[], bool] | None = None,
    ):
        self.a, self.arch, self.st, self.ctx, self.hsrc = a, arch, st, ctx, hsrc
        self.dev, self.work, self.tdir, self.capd = dev, work, tdir, capd
        self.sig, self.todo, self.last_app, self.ends_too = sig, todo, last_app, ends_too
        self.mtp_choice, self.head_choice, self.clock = mtp_choice, head_choice, clock
        self.t0, self.log, self.worker_active = t0, log, worker_active
        self.shared_store_cls, self.dense_part_fn = shared_store_cls, dense_part_fn
        self.cap_coord, self.lead_gate_fn = cap_coord, lead_gate_fn
        self._cache: dict = {"layer_idx": None, "layer": None}

    def _acquire_layer(self, layer_idx: int):
        return self.get_layer(layer_idx) if self.a.worker else self.arch.build_layer(layer_idx)

    def clear_layer(self) -> None:
        if self._cache["layer"] is not None:
            self._cache["layer"] = None
            self._cache["layer_idx"] = None
            free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)

    def get_layer(self, layer_idx: int):
        if self._cache["layer_idx"] == layer_idx and self._cache["layer"] is not None:
            return self._cache["layer"]
        self.clear_layer()
        blk_new = self.arch.build_layer(layer_idx)
        self._cache["layer_idx"], self._cache["layer"] = layer_idx, blk_new
        return blk_new

    def work_layer(self, name: str, who: str = "worker") -> bool:
        l = -1 if name == "MTP" else int(name[1:])
        if (self.work / "layers" / f"{name}.pt").exists():
            return False
        store = self.shared_store_cls(name, lead=False)
        if who == "lead" and self.lead_gate_fn is not None:
            store.gate = self.lead_gate_fn
        blk, hl, did = None, None, False
        if (l >= 0 and (self.capd / f"{name}.dense.pt").exists() and not (store.dir / "dense.pt").exists()
                and store.claim("dense") and not (store.dir / "dense.pt").exists()):
            hres = load_dense_task(self.capd / f"{name}.dense.pt")
            if hres is not None:
                t = time.time()
                build_dense = getattr(self.arch, "build_dense_rounding_layer", None)
                use_dense_only = build_dense is not None and not self.ctx.up_on
                if use_dense_only:
                    self.clear_layer()
                    blk = build_dense(l)
                else:
                    blk = self.get_layer(l) if self.a.worker else self.arch.build_layer(l)
                try:
                    hl = self.hsrc.layer(l) if self.hsrc is not None else {"dense": None, "experts": None}
                except InputError:
                    if (self.work / "layers" / f"{name}.pt").exists():
                        return did
                    raise
                with self.clock.phase("rounding"):
                    store.before()
                    dp = self.dense_part_fn(blk, l, hres, hl["dense"], dataclasses.replace(self.ctx, signs_done=set()))
                if use_dense_only:
                    blk = None
                task = dict(by=who, host=platform.node(), pid=os.getpid(), sec=round(time.time() - t, 1))
                atomic_write_json(store.dir / "dense.task.json", task)
                store.save("dense", dp)
                self.log(f"{who}: {name} dense task {task['sec']:.0f}s")
                del hres
                did = True
        if self.arch.moe:
            E = self.st.value(self.arch.tc, "num_experts")
            if l >= 0:
                pfx_t, ctx_t = self.arch.layer_prefix(l), self.ctx
            else:
                _ml, _kp = self.arch.mtp_records
                pfx_t, ctx_t = self.st.drafting["prefix"] + _kp, _mtp_ctx(self.ctx, self.mtp_choice, self.a)
            tp_w = plan_expert_tap_chunks(E, self.a.tap_chunk, self.a.expert_chunk, ctx_t, pfx_t, self.st.experts_module)
            taps = [f"t{c0:04d}" for c0, _, _ in tp_w]
            keys_of = {f"t{c0:04d}": ks for c0, _, ks in tp_w}
            open_ = [t for t in taps if is_claimable(store.dir / f"{t}.claim", [store.dir / f"{k}.pt" for k in keys_of[t]])]
            calls = None
            if open_:
                try:
                    calls = load_calls(self.capd / f"{name}.calls.pt")
                except FileNotFoundError:
                    pass
            shared_dn_hout = None
            if calls is not None:
                try:
                    if l >= 0:
                        blk = blk if blk is not None else (self.get_layer(l) if self.a.worker else self.arch.build_layer(l))
                        hl = hl or (self.hsrc.layer(l) if self.hsrc is not None else {"dense": None, "experts": None})
                        exb, hx = self.arch.experts(blk), hl["experts"]
                        shared_dn_hout = shared_down_hout_from_dense(
                            hl.get("dense"), int(exb.gate_up_proj.shape[2]), self.st, l
                        )
                        hl["dense"] = None
                        args = (l, self.arch.layer_prefix(l), f"L{l}", "", dataclasses.replace(self.ctx, signs_done=set()))
                    else:
                        self.clear_layer()
                        blk = self.arch.build_mtp()
                        hm_w = self.hsrc.mtp() if self.hsrc is not None else {"dense": None, "experts": None}
                        hx = hm_w["experts"]
                        exb = self.arch.experts(self.arch.mtp_layer(blk))
                        ml, kp = self.arch.mtp_records
                        shared_dn_hout = shared_down_hout_from_dense(
                            hm_w.get("dense"), int(exb.gate_up_proj.shape[2]), self.st, ml, kp=kp
                        )
                        del hm_w
                        args = (ml, self.st.drafting["prefix"] + kp, "MTP", kp, _mtp_ctx(self.ctx, self.mtp_choice, self.a))
                except InputError:
                    if (self.work / "layers" / f"{name}.pt").exists():
                        calls = None
                    else:
                        raise
            if calls is not None:
                prior_etap = prior_etap_apps = None
                if l >= 0 and (self.capd / f"{name}.etap.json").is_file():
                    em = json.loads((self.capd / f"{name}.etap.json").read_text())
                    if em.get("sig") != self.sig:
                        raise RuntimeError(f"{name}.etap.json: signature mismatch")
                    prior_etap = Path(em["etap_dir"])
                    prior_etap_apps = list(em["apps"])
                self.log(f"{who}: {name}, {len(open_)} open expert chunks")
                with self.clock.phase("rounding"):
                    round_experts(exb, *args[:4], calls, hx, args[4], self.log, tap_chunk=self.a.tap_chunk,
                                  chunks=store, shared_down_hout=shared_dn_hout,
                                  prior_etap=prior_etap, prior_etap_sig=(self.sig if prior_etap is not None else None),
                                  prior_etap_apps=prior_etap_apps)
                del exb, calls, shared_dn_hout
                did = True
        if blk is not None and not (self.a.worker and l >= 0 and blk is self._cache["layer"]):
            del blk, hl
            free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
        return did

    def work_dense_shards(self, who: str = "worker", *, only_layer: int | None = None, gate=None) -> bool:
        if not self.capd.exists() or self.a.record_to:
            return False
        did = False
        for mp in sorted(self.capd.glob("L[0-9]*.dshards/manifest_*.json")):
            dcap = mp.parent
            try:
                man = json.loads(mp.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if man.get("sig") != self.sig:
                continue
            l = int(man["layer"])
            if (only_layer is not None and l != only_layer) or l not in self.todo or (self.work / "layers" / f"L{l:03d}.pt").exists():
                continue
            store = self.shared_store_cls(f"L{l:03d}", lead=False)
            if gate is not None:
                store.gate = gate
            open_tasks = [mt for mt in man.get("tasks", [])
                          if is_claimable(store.dir / f"{mt['tag']}.claim", store.dir / f"{mt['tag']}.pt")]
            if not open_tasks:
                continue
            blk, pfx = None, self.arch.layer_prefix(l)
            try:
                for mt in open_tasks:
                    if not mp.is_file() or (self.work / "layers" / f"L{l:03d}.pt").exists():
                        break
                    tag = mt["tag"]
                    if (store.dir / f"{tag}.pt").exists() or not store.claim(tag) or (store.dir / f"{tag}.pt").exists():
                        continue
                    try:
                        hres_sub, hout_sub = load_dense_shard_inputs(dcap, man, mt)
                    except FileNotFoundError:
                        break
                    if blk is None:
                        blk = self.get_layer(l) if self.a.worker else self.arch.build_layer(l)
                    t0 = time.time()
                    with self.clock.phase("rounding"):
                        store.before()
                        r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                              dataclasses.replace(self.ctx, signs_done=set()), self.log, only=set(mt["names"]))
                    store.save(tag, {"records": r, "stats": s, "orig": o})
                    self.log(f"{who}: L{l:03d} dense shard {tag} ({','.join(mt['names'])}) {time.time() - t0:.1f}s")
                    del hres_sub, hout_sub, r, s, o
                    did = True
            finally:
                if blk is not None and not (self.a.worker and blk is self._cache["layer"]):
                    del blk
                    free_cuda_mem(torch.device(self.dev), min_free_gib=16.0)
        return did

    def run_swap_verify(self) -> None:
        name = f"L{self.a.swap_verify:03d}"
        if not (self.tdir / "capture" / f"{name}.calls.pt").exists():
            raise SystemExit(f"--swap-verify {self.a.swap_verify}: no captured calls of {name} in {self.tdir}/capture "
                             f"(the layer is not open in this copy)")
        did = self.work_layer(name, who="swap-verify")
        self.log(f"swap-verify: {name} {'re-rounded' if did else 'NOTHING re-rounded (no part left missing)'}")

    def run_worker_loop(self, state_p: Path) -> None:
        from fitq.convert.assembly import work_table_shards
        from fitq.convert.ends import work_head_chunks

        tparts_dir = self.work / "layers" / "TABLE.parts"
        idle0, beat_t, idle_sleep = None, time.time(), 0.1
        while True:
            if self.cap_coord.capture_work(self.clock, self.get_layer, self.clear_layer):
                idle0 = None
                idle_sleep = 0.1
                continue
            if self.work_dense_shards():
                idle0 = None
                idle_sleep = 0.1
                continue
            if (not self.a.record_to and self.head_choice not in ("int8row", "exact")
                    and (self.capd / "HEAD.dshards" / "manifest.json").is_file()):
                self.clear_layer()
                if work_head_chunks(self.arch, self.ctx, self.a, self.head_choice,
                                    self.shared_store_cls("HEAD", lead=False), self.capd / "HEAD.dshards",
                                    self.sig, self.log):
                    idle0 = None
                    idle_sleep = 0.1
                    continue
            if not self.a.record_to and self.a.table != "exact" and tparts_dir.is_dir():
                if any(tparts_dir.glob("*.shards/manifest.json")):
                    self.clear_layer()
                    with self.clock.phase("rounding"):
                        if work_table_shards(
                            self.arch, self.st, self.a, self.dev, tparts_dir, self.log,
                            who="worker", on_active=self.worker_active,
                        ):
                            idle0 = None
                            idle_sleep = 0.1
                            continue
            pend = sorted({p.name.split(".")[0] for g in ("*.calls.pt", "*.dense.pt") for p in self.capd.glob(g)}
                          if self.capd.exists() and not self.a.record_to else ())
            pend = [n for n in pend if (n == "MTP" or int(n[1:]) in self.todo)
                    and not (self.work / "layers" / f"{n}.pt").exists()]
            did = False
            for name in pend:
                did = self.cap_coord.capture_work(self.clock, self.get_layer, self.clear_layer) or did
                did = self.work_layer(name) or did
            if did:
                idle0 = None
                idle_sleep = 0.1
                continue
            dshards_left = any(
                int(mp.parent.name[1:].split(".")[0]) in self.todo
                and not (self.work / "layers" / f"{mp.parent.name.split('.')[0]}.pt").exists()
                for mp in self.capd.glob("L[0-9]*.dshards/manifest_*.json")
            ) if self.capd.exists() and not self.a.record_to else False
            tshards_left = (
                any(tparts_dir.glob("*.shards/manifest.json"))
                if not self.a.record_to and tparts_dir.is_dir() else False
            )
            cur_state = json.loads(state_p.read_text())
            cur_phase = cur_state.get("phase")
            if cur_phase is not None:
                can_exit = (cur_phase in WORKER_EXIT_PHASES) and not pend and not dshards_left and not tshards_left
            else:
                mtp_left = (self.ends_too and self.arch.has_mtp and self.mtp_choice is not None
                            and not self.a.record_to and not (self.work / "layers" / "MTP.pt").exists())
                head_left = (self.ends_too and self.head_choice not in ("int8row", "exact")
                             and not self.a.record_to and not (self.work / "layers" / "HEAD.done").exists())
                can_exit = (cur_state["next"] > self.last_app and not pend and not dshards_left
                            and not tshards_left and not mtp_left and not head_left)
            if can_exit:
                self.clear_layer()
                self.log(f"worker: no work left (phase={cur_phase})")
                return
            if self.a.budget_min and (time.time() - self.t0) / 60 > self.a.budget_min - 1:
                self.log("worker: budget reached while idle")
                sys.exit(3)
            idle0 = idle0 or time.time()
            if time.time() - beat_t > 60:
                self.worker_active()
                beat_t = time.time()
            if self.a.idle_exit_min is not None and (time.time() - idle0) / 60 > self.a.idle_exit_min:
                self.log(f"worker: idle {self.a.idle_exit_min} min, card released (exit 3)")
                sys.exit(3)
            time.sleep(idle_sleep)
            idle_sleep = min(1.0, idle_sleep * 2.0)
