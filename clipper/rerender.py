"""``python -m clipper rerender --campaign <name>``: rebuild clips in the headline/story style.

For every clip of the campaign that has NOT been posted anywhere (no post publishing, pending
public, published or handed off), the story segments and headline are regenerated from the
moment window around the clip (LLM chain -> heuristic, same rules as selection), the clip goes
back through the gate and the worker renders it again.  Unposted queue rows are removed and
re-created after the new render, so nothing that was already published is ever posted twice.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import media
from .config import AppConfig
from .db import Database, dumps, loads
from .select.base import CandidateInfo
from .approval import discard_posts, old_style, purge_queue
from .select.heuristic import story_fallback
from .select.runner import ProviderFactory, _ref_id, brief_for, choose, make_providers, story_clip_fields
from .story import intensity_string, moment_window
from .transcribe import segments_from_json, segments_to_json, slice_segments

log = logging.getLogger(__name__)

POSTED = ("publishing", "pending_public", "published", "handoff_sent")
REBUILDABLE = ("selected", "approved", "rendered", "failed", "rejected")


def eligible_clips(db: Database, campaign_id: int, include_restyled: bool = False, cfg=None, camp=None) -> list[dict]:
    rows = db.all(
        f"SELECT * FROM clips c WHERE campaign_id = ? AND status IN ({','.join('?' * len(REBUILDABLE))}) "
        f"AND files_deleted_at IS NULL "
        f"AND NOT EXISTS (SELECT 1 FROM posts p WHERE p.clip_id = c.id AND p.status IN ({','.join('?' * len(POSTED))})) "
        "ORDER BY id",
        (campaign_id, *REBUILDABLE, *POSTED),
    )
    out = []
    for r in rows:
        r = dict(r)
        if r["status"] == "rejected" and not (r.get("render_path") or ""):
            continue  # never rendered: a gate rejection, not an old-style render
        if r.get("owner_state") == "rejected" or (r.get("reject_reason") or "").startswith("discarded"):
            continue  # you rejected it, or reanalyze replaced it
        current = r.get("render_style") == "headline" if cfg is None else not old_style(r, camp, cfg)
        if not include_restyled and current and r.get("segments_json"):
            continue
        if not Path(r["media_path"]).is_file():
            log.info("clip %d: media %s is gone; skipped", r["id"], r["media_path"])
            continue
        out.append(r)
    return out


def _intensity(media_path: str, w0: float, w1: float, energy_fn: Callable) -> str:
    try:
        if not media.has_audio(media_path):
            return ""
        rms = energy_fn(media_path, hop_s=1.0, start=w0, dur=w1 - w0)
    except Exception as e:
        log.debug("intensity unavailable: %s", e)
        return ""
    db = np.maximum(20 * np.log10(np.maximum(np.asarray(rms, dtype=float), 1e-5)), -60.0)
    return intensity_string(list(db - db.min())) if len(db) else ""


def moment_for(db: Database, clip: dict, cand: Optional[dict]) -> tuple[float, float, Optional[str], Optional[float]]:
    """(win_start, win_end, transcript_json, peak) of the moment around a clip, media-relative."""
    peak = (cand or {}).get("peak_t")
    if peak is None or not clip["start"] <= peak <= clip["end"]:
        peak = (clip["start"] + clip["end"]) / 2
    src = db.one("SELECT * FROM sources WHERE id = ?", (cand["source_id"],)) if cand and cand.get("source_id") else None
    if src and src["transcript_path"] and Path(src["transcript_path"]).is_file() and src["duration"]:
        w0, w1 = moment_window(peak, float(src["duration"]))
        data = json.loads(Path(src["transcript_path"]).read_text())
        segs = slice_segments(segments_from_json(json.dumps(data.get("transcript", []))), w0, w1)
        return w0, w1, segments_to_json(segs), peak
    # live windows (or sources without analysis): the candidate's own media window
    w0 = (cand or {}).get("win_start", clip["start"])
    w1 = (cand or {}).get("win_end", clip["end"])
    return float(w0), float(w1), (cand or {}).get("transcript_json"), peak


def rerender_campaign(db: Database, cfg: AppConfig, campaign: str, provider_factory: ProviderFactory = make_providers,
                      include_restyled: bool = False, dry_run: bool = False, limit: Optional[int] = None,
                      energy_fn: Callable = media.rms_series, now: Optional[float] = None) -> dict:
    now = now or time.time()
    camp = cfg.campaign(campaign)
    if camp is None:
        raise SystemExit(f"unknown campaign {campaign!r}")
    if camp.effective_layout() != "headline":
        raise SystemExit(f"campaign {campaign!r} uses layout {camp.layout!r}; set layout: auto or headline first")
    cid = db.campaign_id(camp.name)
    purged = purge_queue(db, cfg, camp) if not dry_run else {"old_style": 0, "to_approval": 0}
    clips = eligible_clips(db, cid, include_restyled, cfg, camp)[: limit or None]
    stats = {"eligible": len(clips), "rebuilt": 0, "kept_old": 0, "skipped_posted": int(db.scalar(
        f"SELECT COUNT(DISTINCT clip_id) FROM posts p JOIN clips c ON c.id = p.clip_id WHERE c.campaign_id = ? "
        f"AND p.status IN ({','.join('?' * len(POSTED))})", (cid, *POSTED)) or 0), "selector": None, "dry_run": dry_run,
        "fallback": 0, "clips": [], "purged": purged}
    if dry_run or not clips:
        stats["clip_ids"] = [c["id"] for c in clips]
        return stats
    batch = cfg.llm.max_story_batch
    for i in range(0, len(clips), batch):
        group = clips[i:i + batch]
        cands, rows = [], {}
        for clip in group:
            cand = db.one("SELECT * FROM candidates WHERE id = ?", (clip["candidate_id"],))
            cand = dict(cand) if cand else None
            w0, w1, tjson, peak = moment_for(db, clip, cand)
            info = CandidateInfo(
                id=clip["id"], campaign=camp.name, source_mode=camp.source_mode, edit_style="story", win_start=w0,
                win_end=w1, peak_t=peak, score=float((cand or {}).get("score") or 0.0),
                transcript="\n".join(f"[{s.start:.1f}] {s.text}" for s in segments_from_json(tjson) if s.text),
                streamer=(cand or {}).get("streamer"), intensity=_intensity(clip["media_path"], w0, w1, energy_fn),
                segments=segments_from_json(tjson),
            )
            cands.append(info)
            rows[clip["id"]] = {"media_path": clip["media_path"], "transcript_json": tjson, "win_start": w0,
                                "win_end": w1, "media_offset": clip["abs_start"] - clip["start"]}
        briefs = {camp.name: brief_for(camp, len(cands), cfg)}  # rebuilding doesn't use the daily quota
        decisions, selector = choose(db, cfg, cands, briefs, provider_factory, now)
        stats["selector"] = selector
        by_id = {c.id: c for c in cands}
        for d in decisions:
            clip = next(c for c in group if c["id"] == d.candidate_id)
            if not d.keep or not d.segments:
                # the clip already exists, so a "drop" isn't final here: rebuild it as one continuous piece
                why = d.note.removeprefix("invalid: ") if d.note else "the selector kept no story for this moment"
                fb = story_fallback(by_id[clip["id"]], briefs[camp.name], d if d.segments else None, why)
                if fb is None:
                    stats["kept_old"] += 1
                    stats["clips"].append((clip["id"], "unchanged", f"no story and no 15-25 s piece fits: {why}"))
                    log.warning("clip %d: left unchanged (%s)", clip["id"], why)
                    continue
                d = fb
            r = rows[clip["id"]]
            fields = story_clip_fields(d, r, cfg, camp, energy_fn)
            n_segs = len(loads(fields["segments_json"], []))
            fallback = d.note.startswith("fallback")
            with db.tx():
                discard_posts(db, clip["id"], "rebuilt by rerender")
                db.update("clips", clip["id"], status="selected", edit_style="story", hook=d.hook, caption=d.caption,
                          hashtags_json=dumps(d.hashtags), ref_id=_ref_id(cfg, d.ref_id),
                          selector=f"rerender/{selector}" + ("+fallback" if fallback else ""),
                          abs_start=r["media_offset"] + fields["start"], abs_end=r["media_offset"] + fields["end"],
                          render_attempts=0, reject_reason=None, owner_state=None, story_note=d.note or None, **fields)
            stats["rebuilt"] += 1
            stats["fallback"] += int(fallback)
            stats["clips"].append((clip["id"], f"{n_segs}-segment" + (" fallback" if fallback else " story"), d.note or ""))
            log.info("clip %d rebuilt as a %d-segment %s: %r%s", clip["id"], n_segs, "fallback" if fallback else "story",
                     d.hook, f" [{d.note}]" if d.note else "")
    return stats
