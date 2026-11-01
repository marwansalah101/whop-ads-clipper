"""``python -m clipper reanalyze --campaign <name> [--source <id>] [--full] [--dry-run]``.

Re-runs moment detection and story selection on a campaign's file sources with the current
pipeline, replacing what the old pipeline made:

* kept: clips with any post publishing / pending public / published / handed off, and clips you
  approved in Telegram; their moments stay taken (``max_reposts`` is respected for new ones);
* discarded: every other clip from the source (status rejected, reason "discarded by reanalyze",
  unposted queue rows -> discarded, render file deleted) and their candidates (-> superseded, so
  those moments can be proposed again);
* detection reuses the cached transcript and scene cuts (``--full`` re-transcribes, ~1-2 h for 3 h
  of audio on a t4g.small), at ~1 candidate per ``candidate_every_min`` minutes;
* new candidates are held (the worker can't pick them) and selected right here, outside the daily
  clip quota; the worker then gates, renders and sends them for approval as usual.
Clips that are rendering right now are left alone.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from . import media
from .approval import discard_posts, is_posted, purge_queue
from .config import AppConfig, Campaign
from .db import Database
from .detect.variants import story_target
from .select.runner import (CampaignBrief, ProviderFactory, apply_decisions, brief_for, candidate_info, choose,
                            funnel_line, make_providers)

log = logging.getLogger(__name__)


def campaign_sources(db: Database, campaign_id: int, source_id: Optional[int] = None) -> list[dict]:
    sql = "SELECT * FROM sources WHERE campaign_id = ? AND status IN ('analyzed', 'ready', 'error')"
    params: tuple = (campaign_id,)
    if source_id is not None:
        sql += " AND id = ?"
        params += (source_id,)
    return [dict(r) for r in db.all(sql + " ORDER BY id", params)]


def plan_source(db: Database, src: dict) -> dict:
    """Which clips of a source stay and which are discarded."""
    key = f"file:{src['id']}"
    keep, discard, busy = [], [], []
    for r in db.all("SELECT * FROM clips WHERE source_key = ? ORDER BY id", (key,)):
        c = dict(r)
        if is_posted(db, c["id"]) or c.get("owner_state") == "approved":
            keep.append(c)
        elif c["status"] == "rendering":
            busy.append(c)
        elif not (c["status"] == "rejected" and (c.get("reject_reason") or "").startswith("discarded")):
            discard.append(c)
    return {"source_key": key, "keep": keep, "discard": discard, "busy": busy}


def discard_source(db: Database, src: dict, plan: dict) -> int:
    keep_cands = {c["candidate_id"] for c in plan["keep"] + plan["busy"]}
    files = []
    with db.tx():
        for c in plan["discard"]:
            discard_posts(db, c["id"], "discarded by reanalyze")
            db.update("clips", c["id"], status="rejected", reject_reason="discarded by reanalyze")
            if c.get("render_path"):
                files.append(c["render_path"])
        rows = db.all("SELECT id FROM candidates WHERE source_key = ? AND status != 'superseded'", (plan["source_key"],))
        n = 0
        for r in rows:
            if r["id"] not in keep_cands:
                db.update("candidates", r["id"], status="superseded", error="reanalyze")
                n += 1
    for f in files:
        Path(f).unlink(missing_ok=True)
    return n


def select_held(db: Database, cfg: AppConfig, camp: Campaign, source_key: str, provider_factory: ProviderFactory,
                energy_fn: Callable, now: float) -> dict:
    stats = {"candidates": 0, "kept": 0, "dropped": 0, "fallback": 0, "selector": None}
    rows = [r for r in db.all("SELECT * FROM candidates WHERE source_key = ? AND status = 'hold' ORDER BY score DESC, id",
                              (source_key,))]
    batch = cfg.llm.max_story_batch
    for i in range(0, len(rows), batch):
        group = rows[i:i + batch]
        cands = [candidate_info(r, camp) for r in group]
        briefs: dict[str, CampaignBrief] = {camp.name: brief_for(camp, len(cands), cfg)}  # outside the daily quota
        decisions, selector = choose(db, cfg, cands, briefs, provider_factory, now)
        res = apply_decisions(db, cfg, decisions, cands, {r["id"]: r for r in group}, f"reanalyze/{selector}",
                              int(now), energy_fn)
        stats["candidates"] += len(cands)
        for k in ("kept", "dropped", "fallback"):
            stats[k] += res[k]
        stats["selector"] = selector
    db.execute("UPDATE candidates SET status = 'ready' WHERE source_key = ? AND status = 'hold'", (source_key,))
    return stats


def reanalyze(db: Database, cfg: AppConfig, campaign: str, worker=None, source_id: Optional[int] = None,
              full: bool = False, dry_run: bool = False, provider_factory: ProviderFactory = make_providers,
              energy_fn: Callable = media.rms_series, now: Optional[float] = None) -> dict:
    now = now or time.time()
    camp = cfg.campaign(campaign)
    if camp is None:
        raise SystemExit(f"unknown campaign {campaign!r}")
    if camp.source_mode != "file":
        raise SystemExit(f"campaign {campaign!r} is live_twitch: reanalyze works on file sources")
    cid = db.campaign_id(camp.name)
    srcs = campaign_sources(db, cid, source_id)
    if source_id is not None and not srcs:
        raise SystemExit(f"source {source_id} not found in campaign {campaign!r} (or not downloaded yet)")
    out: dict = {"dry_run": dry_run, "purged": {"old_style": 0, "to_approval": 0}, "sources": []}
    if not dry_run:
        out["purged"] = purge_queue(db, cfg, camp)
    for src in srcs:
        plan = plan_source(db, src)
        target = story_target(src["duration"] or 0.0, camp.max_variants, camp.candidate_every_min) \
            if camp.effective_layout() == "headline" else camp.max_variants
        info = {"source": src["id"], "duration_min": round((src["duration"] or 0) / 60, 1), "target": target,
                "keep": [c["id"] for c in plan["keep"]], "discard": [c["id"] for c in plan["discard"]],
                "busy": [c["id"] for c in plan["busy"]]}
        out["sources"].append(info)
        if dry_run:
            continue
        info["superseded"] = discard_source(db, src, plan)
        if worker is None:
            raise RuntimeError("reanalyze needs a worker for detection")
        cached = bool(src.get("transcript_path")) and Path(src["transcript_path"]).is_file()
        db.kv_set(f"topup:{src['id']}", now)
        if full or not cached:
            log.info("source %d: full re-analysis (transcription + scene detection)", src["id"])
            worker.analyze_source(src, now, candidate_status="hold")
        else:
            from .heavy import heavy_job

            with heavy_job("reanalyze"):
                worker.make_variants(dict(db.one("SELECT * FROM sources WHERE id = ?", (src["id"],))), status="hold")
        info["detected"] = int(db.scalar("SELECT COUNT(*) FROM candidates WHERE source_key = ? AND status = 'hold'",
                                         (plan["source_key"],)) or 0)
        info["selection"] = select_held(db, cfg, camp, plan["source_key"], provider_factory, energy_fn, now)
        info["funnel"] = funnel_line(db, plan["source_key"])
        log.info("reanalyze source %d: %s", src["id"], info["funnel"])
    return out
