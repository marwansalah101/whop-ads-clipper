"""Batch selection: one LLM call per batch, validated, retried once; provider chain then heuristic fallback."""
from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional, Union

from ..alerts import alert
from ..config import AppConfig, Campaign
from ..db import Database, dumps, loads
from ..errors import SelectionError
from ..timeutil import local_day_start
from .. import media
from ..story import (StorySegment, assign_zoom, refine, segments_to_json, story_range, total_length,
                     validate_segments)
from ..transcribe import Segment, segments_from_json, slice_segments, words_in_range
from .base import (BatchOutput, CampaignBrief, CandidateInfo, Decision, LLMProvider, OUTPUT_SCHEMA, build_prompt,
                   enforce_quota, parse_output, validate_partial)
from .heuristic import heuristic_decisions

STORY_ENERGY_HOP = 0.05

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


def brief_for(camp: Campaign, remaining: int, cfg: Optional[AppConfig] = None) -> CampaignBrief:
    r = camp.rules
    b = CampaignBrief(camp.name, r.min_s, r.max_s, list(r.required_tags), list(r.required_text),
                      list(r.banned_words), max(0, remaining), list(camp.extra_hashtags), people=list(camp.people),
                      brief=camp.brief, caption_format=camp.caption_format)
    if cfg is not None:
        b.headline_max_chars, b.headline_max_lines = cfg.render.headline_max_chars, cfg.render.headline_max_lines
    return b


def llm_select(provider: LLMProvider, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief],
               winners: Optional[list[dict]] = None, losers: Optional[list[dict]] = None,
               style_context: Optional[str] = None) -> list[Decision]:
    """One call, validated per candidate.

    Unparseable output or a failed call: the whole batch is retried once with the error fed back.
    Candidates whose decision breaks a rule are regenerated once (only those, with their problems
    fed back); if they are still invalid they are dropped, the valid ones are kept.
    """
    feedback: Optional[str] = None
    last_err: Optional[Exception] = None
    todo = list(cands)
    final: dict[int, Decision] = {}
    for attempt in range(2):
        prompt = build_prompt(todo, briefs, error_feedback=feedback, winners=winners, losers=losers,
                              style_context=style_context)
        try:
            raw = provider.complete(prompt, OUTPUT_SCHEMA)
            out: BatchOutput = parse_output(raw)
        except SelectionError as e:
            last_err, feedback = e, str(e)
            log.warning("%s attempt %d invalid: %s", provider.name, attempt + 1, e)
            continue
        except Exception as e:  # provider crashed / timed out / auth
            last_err, feedback = e, f"call failed: {e}"
            log.warning("%s attempt %d failed: %s", provider.name, attempt + 1, e)
            continue
        result, failed, batch_problems = validate_partial(out, todo, briefs)
        if batch_problems:
            log.warning("%s attempt %d: %s", provider.name, attempt + 1, "; ".join(batch_problems)[:500])
        for d in result:
            final[d.candidate_id] = d
        if not failed:
            break
        problems = [x for probs in failed.values() for x in probs]
        if attempt == 0:
            log.warning("%s: %d candidate(s) broke rules, regenerating them once: %s", provider.name, len(failed),
                        "; ".join(problems)[:500])
            todo = [c for c in todo if c.id in failed]
            feedback = "; ".join(problems[:30]) + ". Answer again for ONLY these candidate_ids: " + \
                ", ".join(str(i) for i in failed)
            last_err = SelectionError(feedback)
            continue
        log.warning("%s: dropping %d candidate(s) still invalid after regeneration: %s", provider.name, len(failed),
                    "; ".join(problems)[:500])
        for cid in failed:
            final[cid] = Decision(candidate_id=cid, keep=False)
    if not final:
        raise SelectionError(f"{provider.name} failed twice: {last_err}")
    for c in cands:  # parse failure on the regeneration round: drop what was being regenerated
        final.setdefault(c.id, Decision(candidate_id=c.id, keep=False))
    return enforce_quota([final[c.id] for c in cands], cands, briefs)


def window_segments(transcript_json: Optional[str], start: float, end: float) -> list[Segment]:
    return slice_segments(segments_from_json(transcript_json), start, end)


def refine_story(segs: list[StorySegment], media_path: str, words, win: tuple[float, float], min_s: float, max_s: float,
                 cfg: AppConfig, energy_fn: Callable = media.rms_series) -> list[StorySegment]:
    """Trim silence at segment edges (energy VAD), snap cuts to word boundaries, assign zoom.

    Falls back to the unrefined segments if refinement would break the story rules.
    """
    energy, offset = None, win[0]
    try:
        if media_path and os.path.isfile(media_path) and media.has_audio(media_path):
            energy = energy_fn(media_path, hop_s=STORY_ENERGY_HOP, start=win[0], dur=win[1] - win[0])
    except Exception as e:  # energy is an optimisation; words still snap the cuts
        log.warning("story edge energy unavailable for %s: %s", media_path, e)
    out = refine(segs, words, energy, STORY_ENERGY_HOP, offset, win)
    if validate_segments(out, win[0], win[1], min_s, max_s):
        lo, _ = story_range(min_s, max_s)
        log.info("refined story invalid (total %.1fs, min %.1fs); keeping the selector's cuts", total_length(out), lo)
        out = [StorySegment(s.start, s.end, s.role) for s in segs]
    return assign_zoom(out, cfg.render.reaction_zoom, cfg.render.reveal_zoom)


def story_clip_fields(d: Decision, r, cfg: AppConfig, camp: Campaign, energy_fn: Callable = media.rms_series) -> dict:
    """Clip columns for a story decision: refined segments + the words actually spoken in them."""
    tsegs = segments_from_json(r["transcript_json"])
    words = [w for s in tsegs for w in s.words]
    segs = refine_story(d.story_segments(), r["media_path"], words, (r["win_start"], r["win_end"]),
                        camp.rules.min_s, camp.rules.max_s, cfg, energy_fn)
    spoken = [w for s in segs for w in words_in_range(tsegs, s.start, s.end)]
    return {"start": segs[0].start, "end": segs[-1].end, "segments_json": segments_to_json(segs),
            "transcript_text": " ".join(w.text for w in spoken), "word_count": len(spoken)}


def _ref_id(cfg: AppConfig, ref_id: str) -> Optional[str]:
    """Keep the selector's ref_id only if it names a real, approved reference."""
    if not ref_id:
        return None
    try:
        from ..style_kb import clean_ref_id

        return clean_ref_id(cfg, ref_id)
    except Exception:
        return None


def candidate_info(r, camp: Campaign) -> CandidateInfo:
    signals = loads(r["signals_json"], {}) if "signals_json" in r.keys() else {}
    return CandidateInfo(
        id=r["id"], campaign=camp.name, source_mode=camp.source_mode, edit_style=r["edit_style"],
        win_start=r["win_start"], win_end=r["win_end"], peak_t=r["peak_t"], score=r["score"],
        transcript=transcript_for_window(r["transcript_json"], r["win_start"], r["win_end"]),
        streamer=r["streamer"], intensity=(signals or {}).get("intensity", ""),
        segments=window_segments(r["transcript_json"], r["win_start"], r["win_end"]),
    )


def choose(db: Database, cfg: AppConfig, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief],
           provider_factory: ProviderFactory, now: float) -> tuple[list[Decision], str]:
    """Provider chain -> heuristic. Returns (decisions, selector name)."""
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
    style_context = None
    if any(c.is_story for c in cands):
        try:
            from ..style_kb import prompt_context

            style_context = prompt_context(cfg, cands)
        except ImportError:
            style_context = None
        except Exception:
            log.exception("style references unavailable")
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
            decisions = llm_select(provider, cands, briefs, winners, losers, style_context=style_context)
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
    return decisions, selector


def run_selection(db: Database, cfg: AppConfig, provider_factory: ProviderFactory = make_provider,
                  now: Optional[float] = None, energy_fn: Callable = media.rms_series) -> dict:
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
            briefs[camp.name] = brief_for(camp, remaining, cfg)
        if briefs[camp.name].remaining_today <= 0:
            if camp.source_mode == "live_twitch" and now - r["created_at"] > 24 * 3600:
                db.update("candidates", r["id"], status="dropped", error="stale: daily quota exhausted")
            continue
        if len(cands) >= cfg.llm.max_batch:
            break
        is_story = r["edit_style"] == "story"
        if is_story and sum(1 for c in cands if c.is_story) >= cfg.llm.max_story_batch:
            continue  # story prompts are ~4k chars each; the rest wait for the next batch
        cands.append(candidate_info(r, camp))
        row_by_id[r["id"]] = r
    db.kv_set("select:last_batch_at", now)
    if not cands:
        return stats
    batch_id = int(now)
    decisions, selector = choose(db, cfg, cands, briefs, provider_factory, now)
    stats["selector"] = selector
    stats["candidates"] = len(cands)
    cmap = {c.id: c for c in cands}
    for d in decisions:
        r = row_by_id[d.candidate_id]
        if not d.keep:
            db.update("candidates", r["id"], status="dropped", batch_id=batch_id)
            stats["dropped"] += 1
            continue
        if cmap[r["id"]].is_story and d.segments:
            camp = cfg.campaign(cmap[r["id"]].campaign)
            fields = story_clip_fields(d, r, cfg, camp, energy_fn)
        else:
            segs = segments_from_json(r["transcript_json"])
            words = words_in_range(segs, d.start, d.end)
            fields = {"start": d.start, "end": d.end, "transcript_text": " ".join(w.text for w in words),
                      "word_count": len(words)}
        with db.tx():
            db.insert(
                "clips", campaign_id=r["campaign_id"], candidate_id=r["id"], source_key=r["source_key"],
                media_path=r["media_path"], abs_start=r["media_offset"] + fields["start"],
                abs_end=r["media_offset"] + fields["end"], edit_style=r["edit_style"], hook=d.hook, caption=d.caption,
                hashtags_json=dumps(d.hashtags), selector=selector, ref_id=_ref_id(cfg, d.ref_id), **fields,
            )
            db.update("candidates", r["id"], status="selected", batch_id=batch_id)
        stats["kept"] += 1
        log.info("selected candidate %d (%s) %.1f-%.1f hook=%r", r["id"], cmap[r["id"]].campaign, fields["start"],
                 fields["end"], d.hook)
    return stats
