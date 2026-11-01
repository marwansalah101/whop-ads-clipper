"""Batch selection: one LLM call per batch, validated, retried once; provider chain then heuristic fallback."""
from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional, Union

from ..alerts import alert
from ..config import AppConfig, Campaign
from ..db import Database, dumps
from ..errors import SelectionError
from ..timeutil import local_day_start
from ..transcribe import segments_from_json, slice_segments, words_in_range
from .base import BatchOutput, CampaignBrief, CandidateInfo, Decision, LLMProvider, OUTPUT_SCHEMA, build_prompt, parse_output, validate_decisions
from .heuristic import heuristic_decisions

log = logging.getLogger(__name__)

ProviderFactory = Callable[[AppConfig], Union[None, LLMProvider, list[LLMProvider]]]


def anthropic_allowed(cfg: AppConfig) -> tuple[bool, str]:
    if not cfg.llm.anthropic.enabled:
        return False, "llm.anthropic.enabled is false"
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False, "ANTHROPIC_API_KEY is not set"
    return True, "enabled"


def make_providers(cfg: AppConfig) -> list[LLMProvider]:
    """LLM providers from ``llm.chain`` in order (heuristic is the implicit last resort).

    anthropic_api is included only when it is listed in the chain, explicitly enabled and
    ANTHROPIC_API_KEY is present -- it is never part of the default chain.
    """
    out: list[LLMProvider] = []
    for name in cfg.llm.chain:
        if name == "heuristic":
            break
        if name == "codex_exec":
            from .codex_exec import CodexExecProvider

            out.append(CodexExecProvider(cfg.llm.codex))
        elif name == "anthropic_api":
            ok, why = anthropic_allowed(cfg)
            if not ok:
                log.info("anthropic_api skipped: %s", why)
                continue
            from .anthropic_api import AnthropicProvider

            out.append(AnthropicProvider(cfg.llm.anthropic))
    return out


make_provider = make_providers  # backwards-compatible name


def _as_list(p: Union[None, LLMProvider, list[LLMProvider]]) -> list[LLMProvider]:
    if p is None:
        return []
    return list(p) if isinstance(p, (list, tuple)) else [p]


def clips_today(db: Database, campaign_id: int, tz: str, now: Optional[float] = None) -> int:
    start = local_day_start(now or time.time(), tz)
    return int(db.scalar(
        "SELECT COUNT(*) FROM clips WHERE campaign_id = ? AND created_at >= ? AND status != 'rejected'",
        (campaign_id, start),
    ) or 0)


def transcript_for_window(transcript_json: Optional[str], start: float, end: float) -> str:
    segs = slice_segments(segments_from_json(transcript_json), start, end)
    return "\n".join(f"[{s.start:.1f}] {s.text}" for s in segs if s.text)


def brief_for(camp: Campaign, remaining: int) -> CampaignBrief:
    r = camp.rules
    return CampaignBrief(camp.name, r.min_s, r.max_s, list(r.required_tags), list(r.required_text),
                         list(r.banned_words), max(0, remaining), list(camp.extra_hashtags))


def llm_select(provider: LLMProvider, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief],
               winners: Optional[list[dict]] = None, losers: Optional[list[dict]] = None) -> list[Decision]:
    """One call, validated; on invalid output retry exactly once with the error fed back."""
    feedback: Optional[str] = None
    last_err: Optional[Exception] = None
    for attempt in range(2):
        prompt = build_prompt(cands, briefs, error_feedback=feedback, winners=winners, losers=losers)
        try:
            raw = provider.complete(prompt, OUTPUT_SCHEMA)
            out: BatchOutput = parse_output(raw)
            return validate_decisions(out, cands, briefs)
        except SelectionError as e:
            last_err = e
            feedback = str(e)
            log.warning("%s attempt %d invalid: %s", provider.name, attempt + 1, e)
        except Exception as e:  # provider crashed / timed out / auth
            last_err = e
            feedback = f"call failed: {e}"
            log.warning("%s attempt %d failed: %s", provider.name, attempt + 1, e)
    raise SelectionError(f"{provider.name} failed twice: {last_err}")


def run_selection(db: Database, cfg: AppConfig, provider_factory: ProviderFactory = make_provider,
                  now: Optional[float] = None) -> dict:
    """Select from all 'ready' candidates. Returns stats."""
    now = now or time.time()
    stats = {"candidates": 0, "kept": 0, "dropped": 0, "selector": None}
    camp_rows = {r["id"]: r for r in db.all("SELECT id, name FROM campaigns WHERE active = 1")}
    rows = db.all("SELECT * FROM candidates WHERE status = 'ready' ORDER BY score DESC, id ASC")
    cands: list[CandidateInfo] = []
    briefs: dict[str, CampaignBrief] = {}
    row_by_id = {}
    for r in rows:
        camp_row = camp_rows.get(r["campaign_id"])
        camp = cfg.campaign(camp_row["name"]) if camp_row else None
        if camp is None or not camp.active:
            continue
        if camp.name not in briefs:
            remaining = camp.max_clips_per_day - clips_today(db, r["campaign_id"], cfg.owner.tz, now)
            briefs[camp.name] = brief_for(camp, remaining)
        if briefs[camp.name].remaining_today <= 0:
            if camp.source_mode == "live_twitch" and now - r["created_at"] > 24 * 3600:
                db.update("candidates", r["id"], status="dropped", error="stale: daily quota exhausted")
            continue
        if len(cands) >= cfg.llm.max_batch:
            break
        cands.append(CandidateInfo(
            id=r["id"], campaign=camp.name, source_mode=camp.source_mode, edit_style=r["edit_style"],
            win_start=r["win_start"], win_end=r["win_end"], peak_t=r["peak_t"], score=r["score"],
            transcript=transcript_for_window(r["transcript_json"], r["win_start"], r["win_end"]),
            streamer=r["streamer"],
        ))
        row_by_id[r["id"]] = r
    db.kv_set("select:last_batch_at", now)
    if not cands:
        return stats
    batch_id = int(now)
    winners: list[dict] = []
    losers: list[dict] = []
    try:
        from ..analytics.adapt import Adapter

        ad = Adapter.cached(db, cfg, now)
        if ad.active:
            winners, losers = ad.prompt_examples()
            for name, b in briefs.items():
                camp = cfg.campaign(name)
                if camp is not None:
                    b.preferred_len = ad.length_target(camp.rules, context=f"select/{name}")
    except Exception:
        log.exception("adaptation unavailable; selecting without learned preferences")
    providers: list[LLMProvider] = []
    try:
        providers = _as_list(provider_factory(cfg))
    except Exception as e:
        log.error("cannot create LLM providers: %s", e)
        alert(db, "llm_provider", f"LLM providers {cfg.llm.chain} unavailable ({e}); using heuristic.", cfg.ops.alert_cooldown_h)
    decisions = None
    selector = "heuristic"
    failures: list[str] = []
    for provider in providers:
        try:
            decisions = llm_select(provider, cands, briefs, winners, losers)
            selector = provider.name
            break
        except SelectionError as e:
            db.log_error("select", str(e))
            failures.append(f"{provider.name}: {str(e)[:300]}")
    if failures:
        used = selector if decisions is not None else "heuristic"
        alert(db, "llm_failure", f"LLM selection failed ({'; '.join(failures)[:600]}); {used} used for {len(cands)} candidates.",
              cfg.ops.alert_cooldown_h)
    if decisions is None:
        decisions = heuristic_decisions(cands, briefs)
        selector = "heuristic-fallback" if providers else "heuristic"
    stats["selector"] = selector
    stats["candidates"] = len(cands)
    cmap = {c.id: c for c in cands}
    for d in decisions:
        r = row_by_id[d.candidate_id]
        if not d.keep:
            db.update("candidates", r["id"], status="dropped", batch_id=batch_id)
            stats["dropped"] += 1
            continue
        segs = segments_from_json(r["transcript_json"])
        words = words_in_range(segs, d.start, d.end)
        with db.tx():
            db.insert(
                "clips", campaign_id=r["campaign_id"], candidate_id=r["id"], source_key=r["source_key"],
                media_path=r["media_path"], start=d.start, end=d.end,
                abs_start=r["media_offset"] + d.start, abs_end=r["media_offset"] + d.end,
                edit_style=r["edit_style"], hook=d.hook, caption=d.caption, hashtags_json=dumps(d.hashtags),
                transcript_text=" ".join(w.text for w in words), word_count=len(words), selector=selector,
            )
            db.update("candidates", r["id"], status="selected", batch_id=batch_id)
        stats["kept"] += 1
        log.info("selected candidate %d (%s) %.1f-%.1f hook=%r", r["id"], cmap[r["id"]].campaign, d.start, d.end, d.hook)
    return stats
