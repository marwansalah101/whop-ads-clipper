"""Batch selection: one LLM call per batch, validated, retried once; provider chain then heuristic fallback."""
from __future__ import annotations

import json
import logging
import re
import os
import time
from typing import Callable, Optional, Union

from ..alerts import alert
from ..config import AppConfig, Campaign
from ..db import Database, dumps, loads
from ..errors import SelectionError
from ..timeutil import local_day_start
from .. import media
from ..story import (END_MIN_AFTER_S, MIN_SEG_S, StorySegment, assign_zoom, ending_cut, last_activity, refine,
                     segments_to_json, story_range, total_length, validate_segments)
from ..transcribe import Segment, segments_from_json, slice_segments, words_in_range
from .base import (BatchOutput, CampaignBrief, CandidateInfo, Decision, LLMProvider, OUTPUT_SCHEMA, build_prompt,
                   caption_body, categorize, enforce_quota, parse_output, validate_partial)
from .heuristic import heuristic_decisions, story_fallback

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
        h = cfg.headline.effective()
        b.headline_max_chars, b.headline_max_lines = h.max_chars, h.max_lines
        b.headline_fit = _fit_for(cfg)
    return b


_fit_cache: dict = {}


def _fit_for(cfg: AppConfig):
    """Cached plain-style line counter for this headline config (fonts load once per process)."""
    from ..headline import headline_fit

    key = cfg.headline.model_dump_json()
    if key not in _fit_cache:
        _fit_cache[key] = headline_fit(cfg.headline, cfg.render.width, (cfg.data_dir / "fonts",))
    return _fit_cache[key]


def llm_select(provider: LLMProvider, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief],
               winners: Optional[list[dict]] = None, losers: Optional[list[dict]] = None,
               style_context: Optional[str] = None, feedback: Optional[str] = None) -> list[Decision]:
    """One call, validated per candidate.

    Unparseable output or a failed call: the whole batch is retried once with the error fed back.
    Candidates whose decision breaks a rule are regenerated once (only those, with their problems
    fed back).  Story candidates still invalid after that become a single-segment clip in the same
    style (``story_fallback``); others are dropped.  Every failure is logged with the rules it broke.
    """
    last_err: Optional[Exception] = None
    todo = list(cands)
    final: dict[int, Decision] = {}
    raw_by_id: dict[int, Decision] = {}     # the selector's last invalid answer per candidate
    reasons: dict[int, str] = {}            # why it was invalid, by rule category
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
        for d in out.decisions:
            if d.candidate_id in failed:
                raw_by_id[d.candidate_id] = d
        reasons.update({cid: categorize(probs) for cid, probs in failed.items()})
        for d in result:
            final[d.candidate_id] = d
            reasons.pop(d.candidate_id, None)
        if not failed:
            break
        for cid, why in ((cid, reasons[cid]) for cid in failed):
            log.warning("%s attempt %d: candidate %d invalid -> %s", provider.name, attempt + 1, cid, why)
        if attempt == 0:
            problems = [x for probs in failed.values() for x in probs]
            todo = [c for c in todo if c.id in failed]
            feedback = "; ".join(problems[:30]) + ". Answer again for ONLY these candidate_ids: " + \
                ", ".join(str(i) for i in failed)
            last_err = SelectionError(feedback)
            continue
    if not final and not raw_by_id:
        raise SelectionError(f"{provider.name} failed twice: {last_err}")
    by_id = {c.id: c for c in cands}
    for c in cands:
        if c.id in final:
            continue
        if c.id in reasons:  # still invalid after regeneration (or the regeneration call failed)
            fb = story_fallback(c, briefs[c.campaign], raw_by_id.get(c.id), reasons[c.id]) if c.is_story else None
            if fb is not None:
                log.warning("%s: candidate %d -> single-segment fallback (%s)", provider.name, c.id, reasons[c.id])
                final[c.id] = fb
                continue
            log.warning("%s: candidate %d dropped: %s", provider.name, c.id, reasons[c.id])
            final[c.id] = Decision(candidate_id=c.id, keep=False, note=f"invalid: {reasons[c.id]}"[:1000])
        else:
            final[c.id] = Decision(candidate_id=c.id, keep=False)
    return enforce_quota([final[c.id] for c in cands], cands, briefs)


VOICE_MIN = 7
RATING_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["ratings"],
    "properties": {"ratings": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["candidate_id", "headline", "caption", "why"],
        "properties": {"candidate_id": {"type": "integer"}, "headline": {"type": "integer"},
                       "caption": {"type": "integer"}, "why": {"type": "string"}}}}},
}


def rating_prompt(items: list[dict]) -> str:
    return "\n".join([
        "You review short-form clip copy before it is posted.",
        "For each item rate 1-10 how much the HEADLINE and the CAPTION each sound like a real 19-year-old clip page wrote",
        "them: plain, casual, usually past tense, who did what, like texting a friend. Casual internet tone is GOOD,",
        "not a flaw: a missing apostrophe (didnt), one CAPS word for emphasis, a short question to the viewer.",
        "Stiff, generic, over-written or AI-sounding copy scores low (\"becomes a\", \"then comes\",",
        "\"a whole situation\", announcer tone). A quote headline only scores high if the quote is funny on its own.",
        "Examples that score 9: \"She definitely didnt expect her friend to say THAT 😂\", \"Would you say that's fair? 😂\",",
        "\"This is exactly why the WHOLE internet loves her 😂🙏\". Give a one-line reason. Answer with JSON only.",
        json.dumps(items, ensure_ascii=False, indent=1),
    ])


def voice_check(provider: LLMProvider, decisions: list[Decision], cands: list[CandidateInfo],
                briefs: dict[str, CampaignBrief], style_context: Optional[str] = None) -> list[Decision]:
    """Self-check: the LLM rates each kept story's headline + caption 1-10 for "sounds like a real clip page";
    anything under 7 is regenerated once with the reason fed back (kept only if the new copy is valid)."""
    by_id = {c.id: c for c in cands}
    kept = [d for d in decisions if d.keep and by_id.get(d.candidate_id) and by_id[d.candidate_id].is_story]
    if not kept:
        return decisions
    items = [{"candidate_id": d.candidate_id, "headline": d.hook,
              "caption": caption_body(d.caption, briefs[by_id[d.candidate_id].campaign]),
              "what_was_said": by_id[d.candidate_id].transcript[:500]} for d in kept]
    try:
        raw = provider.complete(rating_prompt(items), RATING_SCHEMA)
        text = raw.strip()
        data = json.loads(text[text.index("{"):text.rindex("}") + 1])
        ratings = {int(r["candidate_id"]): r for r in data.get("ratings", [])}
    except Exception as e:  # the check is a bonus: never lose a valid selection over it
        log.warning("%s voice check unavailable: %s", provider.name, e)
        return decisions
    low = {cid: r for cid, r in ratings.items() if cid in by_id and min(int(r.get("headline", 10)),
                                                                          int(r.get("caption", 10))) < VOICE_MIN}
    for d in kept:
        r = ratings.get(d.candidate_id)
        if r:
            log.info("voice check candidate %d: headline %s/10, caption %s/10 (%s)", d.candidate_id, r.get("headline"),
                     r.get("caption"), str(r.get("why", ""))[:200])
    if not low:
        return decisions
    feedback = "; ".join(
        f"candidate {cid}: headline {r.get('headline')}/10, caption {r.get('caption')}/10 ({str(r.get('why', ''))[:200]})"
        for cid, r in low.items()) + ". Rewrite the headline and caption in the VOICE rules (same moment; keep the " \
        "segments unless they caused it)."
    redo = [by_id[cid] for cid in low]
    try:
        new = {d.candidate_id: d for d in llm_select(provider, redo, briefs, style_context=style_context,
                                                     feedback=feedback)}
    except SelectionError as e:
        log.warning("%s voice regeneration failed: %s", provider.name, e)
        return decisions
    out = []
    for d in decisions:
        nd = new.get(d.candidate_id)
        if nd is not None and nd.keep and not nd.deferred and not nd.note.startswith("fallback"):
            log.info("voice check candidate %d: rewritten %r -> %r", d.candidate_id, d.hook, nd.hook)
            nd = nd.model_copy(update={"note": "; ".join(x for x in (nd.note, "voice rewrite") if x)})
            out.append(nd)
        else:
            out.append(d)
    return out


def window_segments(transcript_json: Optional[str], start: float, end: float) -> list[Segment]:
    return slice_segments(segments_from_json(transcript_json), start, end)


def refine_story(segs: list[StorySegment], media_path: str, words, win: tuple[float, float], min_s: float, max_s: float,
                 cfg: AppConfig, energy_fn: Callable = media.rms_series,
                 motion_fn: Optional[Callable] = media.motion_series) -> list[StorySegment]:
    """Trim silence at segment edges (energy VAD), snap cuts to word boundaries, end the clip at most
    1.5 s after the last speech/reaction (dropping trailing frames without movement), assign zoom.

    Falls back to the unrefined segments if refinement would break the story rules.
    """
    energy, offset = None, win[0]
    usable = bool(media_path) and os.path.isfile(media_path)
    try:
        if usable and media.has_audio(media_path):
            energy = energy_fn(media_path, hop_s=STORY_ENERGY_HOP, start=win[0], dur=win[1] - win[0])
    except Exception as e:  # energy is an optimisation; words still snap the cuts
        log.warning("story edge energy unavailable for %s: %s", media_path, e)
    out = refine(segs, words, energy, STORY_ENERGY_HOP, offset, win)
    if validate_segments(out, win[0], win[1], min_s, max_s, min_segments=min(2, len(segs))):
        lo, _ = story_range(min_s, max_s)
        log.info("refined story invalid (total %.1fs, min %.1fs); keeping the selector's cuts", total_length(out), lo)
        out = [StorySegment(s.start, s.end, s.role) for s in segs]
    out = trim_dead_ending(out, media_path if usable else None, words, energy, offset, win, min_s, max_s, motion_fn)
    return assign_zoom(out, cfg.render.reaction_zoom, cfg.render.reveal_zoom)


def trim_dead_ending(segs: list[StorySegment], media_path: Optional[str], words, energy, offset: float,
                     win: tuple[float, float], min_s: float, max_s: float,
                     motion_fn: Optional[Callable] = media.motion_series) -> list[StorySegment]:
    """End on the payoff: last segment ends <= 1.5 s after the last speech/reaction, minus trailing frames
    with no movement.  If that makes the story too short, the first segment starts earlier instead; if it
    would fall under the campaign minimum, the original ending is kept."""
    if not segs:
        return segs
    last = segs[-1]
    activity = last_activity(last, words, energy, STORY_ENERGY_HOP, offset)
    if activity is None or last.end - activity <= END_MIN_AFTER_S + 0.05:
        return segs
    motion = None
    if media_path and motion_fn is not None:
        try:
            from ..heavy import heavy_job

            with heavy_job("ending"):
                motion = motion_fn(media_path, activity, last.end - activity)
        except Exception as e:
            log.debug("motion check unavailable for %s: %s", media_path, e)
    new_end, why = ending_cut(last, activity, motion)
    cut = last.end - new_end
    if cut < 0.1 or new_end - last.start < MIN_SEG_S:
        return segs
    out = [StorySegment(x.start, x.end, x.role, x.zoom, x.cx, x.cy) for x in segs]
    out[-1].end = new_end
    lo, _hi = story_range(min_s, max_s)
    deficit = lo - total_length(out)
    if deficit > 0:  # make up the length with more setup, never with the dead ending
        first = out[0]
        first.start = round(max(win[0], first.start - deficit), 3)
    if total_length(out) < min_s - 0.05:
        log.info("ending not trimmed: %.1fs would leave %.1fs (< campaign minimum %.0fs)", cut, total_length(out), min_s)
        return segs
    log.info("ending trimmed %.1fs: %.1f -> %.1f (%s)%s", cut, last.end, new_end, why,
             f"; setup starts {segs[0].start - out[0].start:.1f}s earlier" if out[0].start < segs[0].start else "")
    return out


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
            decisions = voice_check(provider, decisions, cands, briefs, style_context)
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


def apply_decisions(db: Database, cfg: AppConfig, decisions: list[Decision], cands: list[CandidateInfo], row_by_id: dict,
                    selector: str, batch_id: int, energy_fn: Callable = media.rms_series) -> dict:
    """Create clips for kept decisions; drop the rest, except quota-deferred ones (they stay ready)."""
    stats = {"kept": 0, "dropped": 0, "deferred": 0, "fallback": 0}
    cmap = {c.id: c for c in cands}
    for d in decisions:
        r = row_by_id[d.candidate_id]
        if d.deferred:
            db.update("candidates", r["id"], status="ready", error="deferred: daily clip quota")
            stats["deferred"] += 1
            continue
        if not d.keep:
            db.update("candidates", r["id"], status="dropped", batch_id=batch_id, error=(d.note or None))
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
        fallback = d.note.startswith("fallback")
        stats["fallback"] += int(fallback)
        with db.tx():
            db.insert(
                "clips", campaign_id=r["campaign_id"], candidate_id=r["id"], source_key=r["source_key"],
                media_path=r["media_path"], abs_start=r["media_offset"] + fields["start"],
                abs_end=r["media_offset"] + fields["end"], edit_style=r["edit_style"], hook=d.hook, caption=d.caption,
                hashtags_json=dumps(d.hashtags), selector=selector + ("+fallback" if fallback else ""),
                ref_id=_ref_id(cfg, d.ref_id), story_note=d.note or None, **fields,
            )
            db.update("candidates", r["id"], status="selected", batch_id=batch_id, error=None)
        stats["kept"] += 1
        log.info("selected candidate %d (%s) %.1f-%.1f hook=%r%s", r["id"], cmap[r["id"]].campaign, fields["start"],
                 fields["end"], d.hook, f" [{d.note}]" if d.note else "")
    return stats


def funnel(db: Database, source_key: str) -> dict:
    """Counts per stage for one source: detected -> selected -> gated -> rendered."""
    cands = {r["status"]: r["n"] for r in db.all(
        "SELECT status, COUNT(*) AS n FROM candidates WHERE source_key = ? GROUP BY status", (source_key,))}
    clips = {r["status"]: r["n"] for r in db.all(
        "SELECT status, COUNT(*) AS n FROM clips WHERE source_key = ? AND COALESCE(reject_reason, '') NOT LIKE 'discarded%' "
        "GROUP BY status", (source_key,))}
    gate_rej = db.all("SELECT reject_reason FROM clips WHERE source_key = ? AND status = 'rejected' "
                      "AND COALESCE(reject_reason, '') NOT LIKE 'discarded%' AND COALESCE(owner_state, '') != 'rejected'",
                      (source_key,))
    reasons: dict[str, int] = {}
    for r in gate_rej:
        key = re.split(r"[ (:]", (r["reject_reason"] or "?").replace("moment already clipped", "max_reposts"), 1)[0]
        key = "max_reposts" if "max_reposts" in (r["reject_reason"] or "") else key
        reasons[key] = reasons.get(key, 0) + 1
    detected = sum(n for st, n in cands.items() if st != "superseded")
    selected = sum(clips.values())
    gated = sum(clips.get(st, 0) for st in ("approved", "rendering", "rendered", "failed"))
    return {"detected": detected, "waiting": cands.get("ready", 0) + cands.get("new", 0) + cands.get("hold", 0),
            "selector_dropped": cands.get("dropped", 0), "selected": selected,
            "fallback": int(db.scalar("SELECT COUNT(*) FROM clips WHERE source_key = ? AND story_note LIKE 'fallback%' "
                                      "AND COALESCE(reject_reason, '') NOT LIKE 'discarded%'", (source_key,)) or 0),
            "gate_pending": clips.get("selected", 0), "gated": gated, "gate_rejected": reasons,
            "owner_rejected": int(db.scalar("SELECT COUNT(*) FROM clips WHERE source_key = ? AND owner_state = 'rejected'",
                                            (source_key,)) or 0),
            "rendered": clips.get("rendered", 0)}


def funnel_line(db: Database, source_key: str) -> str:
    f = funnel(db, source_key)
    rej = ", ".join(f"{n} {k}" for k, n in sorted(f["gate_rejected"].items())) or "0"
    return (f"{source_key}: detected {f['detected']} ({f['waiting']} waiting) -> selected {f['selected']} "
            f"({f['selector_dropped']} dropped by selector, {f['fallback']} fallback) -> gated {f['gated']} "
            f"(rejected: {rej}; {f['gate_pending']} not gated yet) -> rendered {f['rendered']}"
            + (f" ({f['owner_rejected']} rejected by you)" if f["owner_rejected"] else ""))


def run_selection(db: Database, cfg: AppConfig, provider_factory: ProviderFactory = make_provider,
                  now: Optional[float] = None, energy_fn: Callable = media.rms_series) -> dict:
    """Select from all 'ready' candidates. Returns stats."""
    now = now or time.time()
    stats = {"candidates": 0, "kept": 0, "dropped": 0, "deferred": 0, "fallback": 0, "selector": None}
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
        if sum(1 for c in cands if c.campaign == camp.name) >= 2 * briefs[camp.name].remaining_today:
            continue  # enough to fill today's quota with spares; the rest are judged on a later day
        cands.append(candidate_info(r, camp))
        row_by_id[r["id"]] = r
    db.kv_set("select:last_batch_at", now)
    if not cands:
        return stats
    batch_id = int(now)
    decisions, selector = choose(db, cfg, cands, briefs, provider_factory, now)
    stats["selector"] = selector
    stats["candidates"] = len(cands)
    stats.update(apply_decisions(db, cfg, decisions, cands, row_by_id, selector, batch_id, energy_fn))
    for source_key in sorted({r["source_key"] for r in row_by_id.values()}):
        log.info("funnel %s", funnel_line(db, source_key))
    return stats
