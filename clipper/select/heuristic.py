"""No-LLM selector: rank by chat/audio score, template hook, transcript caption."""
from __future__ import annotations

import re
from typing import Optional

from ..headline import headline_problems
from ..story import heuristic_story, quote_headline
from ..transcribe import slice_segments
from .base import (HOOK_MAX_WORDS, CampaignBrief, CandidateInfo, Decision, SegmentOut, contains_banned, enforce_quota,
                   norm_tag)

TEMPLATES = {
    "standard": ["You have to see this", "This moment changed everything", "Nobody saw this coming"],
    "punch_in": ["Look closer at this", "Nobody expected this moment", "Did you catch that?"],
    "wait_for_it": ["Wait for it...", "Keep watching until the end", "Wait for the ending"],
    "text_theory": ["Theory: this changes everything", "Did anyone else notice this?", "This detail explains everything"],
    "slowmo_detail": ["Watch this frame closely", "The detail you missed", "Slow it down. Look."],
    "live": ["{streamer} could not believe this", "Chat went crazy over this", "{streamer} lost it here"],
}

_TS_PREFIX = re.compile(r"\[\d+(?:\.\d+)?\]\s*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def plain_text(transcript: str) -> str:
    return " ".join(_TS_PREFIX.sub("", transcript).split())


def _pick_template(c: CandidateInfo, banned: list[str]) -> str:
    key = "live" if c.source_mode == "live_twitch" else c.edit_style
    opts = TEMPLATES.get(key, TEMPLATES["standard"])
    for i in range(len(opts)):
        h = opts[(c.id + i) % len(opts)].format(streamer=(c.streamer or "He").capitalize())
        if not contains_banned(h, banned):
            return h
    return "Watch this"


def make_hook(c: CandidateInfo, banned: list[str]) -> str:
    text = plain_text(c.transcript)
    if c.source_mode != "live_twitch" and c.edit_style in ("standard", "punch_in"):
        for sent in _SENT_SPLIT.split(text):
            words = sent.split()
            if sent.endswith(("?", "!")) and 3 <= len(words) <= HOOK_MAX_WORDS and not contains_banned(sent, banned):
                return sent
    return _pick_template(c, banned)


def make_caption(c: CandidateInfo, b: CampaignBrief) -> str:
    text = plain_text(c.transcript)
    first = ""
    for sent in _SENT_SPLIT.split(text):
        if 4 <= len(sent.split()) and not contains_banned(sent, b.banned_words):
            first = sent
            break
    if len(first) > 140:
        first = first[:137].rsplit(" ", 1)[0] + "..."
    if not first:
        first = "Wait until you see how this plays out." if c.edit_style == "wait_for_it" else "This one is worth the watch."
    parts = [first] + [rt for rt in b.required_text if rt.lower() not in first.lower()]
    text = " ".join(parts).strip()
    f = b.caption_format
    missing = [m for m in f.required_mentions if m.lower() not in text.lower()]
    if missing:
        text = f"{text} {' '.join(missing)}"
    if f.disclosure_tag:
        text = f"{text}\n{f.disclosure_tag}" if f.disclosure_own_line else f"{text} {f.disclosure_tag}"
    return text


def make_hashtags(b: CampaignBrief) -> list[str]:
    tags: list[str] = []
    for t in list(b.required_tags) + list(b.extra_hashtags) + ["#viral", "#fyp"]:
        nt = norm_tag(t)
        if nt and nt.lower() not in {x.lower() for x in tags} and not contains_banned(nt, b.banned_words):
            tags.append(nt)
    if b.caption_format.max_extra_hashtags is not None:
        req = {t.lower() for t in b.required_tags}
        extra = [t for t in tags if t.lower() not in req][: b.caption_format.max_extra_hashtags]
        tags = [t for t in tags if t.lower() in req or t in extra]
    return tags[:8] if len(b.required_tags) <= 8 else tags


def choose_range(c: CandidateInfo, b: CampaignBrief) -> tuple[float, float] | None:
    avail = c.win_end - c.win_start
    if avail < b.min_s - 0.05:
        return None
    length = min(avail, b.max_s if b.preferred_len is None else max(b.min_s, min(b.max_s, b.preferred_len)))
    peak = c.peak_t if c.peak_t is not None else (c.win_start + c.win_end) / 2
    lead = 0.6 if c.edit_style == "wait_for_it" else 0.4
    start = max(c.win_start, min(peak - lead * length, c.win_end - length))
    return round(start, 2), round(start + length, 2)


def story_headline(c: CandidateInfo, b: CampaignBrief, spoken: str) -> str:
    """No-LLM headline: a short exclamatory quote from the clip, else a safe descriptive line."""
    q = quote_headline(spoken, "😭")
    if q and not contains_banned(q, b.banned_words) and not headline_problems(q, b.people, spoken, b.headline_max_chars,
                                                                                b.headline_max_lines, fit=b.headline_fit):
        return q
    if c.source_mode == "live_twitch":
        return "Here is how this moment played out on stream 😳"
    return "Here is how this whole conversation played out 😳"


def heuristic_story_decision(c: CandidateInfo, b: CampaignBrief) -> Decision:
    segs = heuristic_story(c.win_start, c.win_end, c.peak_t, c.segments, b.min_s, b.max_s)
    if not segs:
        return Decision(candidate_id=c.id, keep=False)
    spoken = " ".join(s.text for seg in segs for s in slice_segments(c.segments, seg.start, seg.end))
    return Decision(candidate_id=c.id, keep=True, start=segs[0].start, end=segs[-1].end,
                    hook=story_headline(c, b, spoken), caption=make_caption(c, b), hashtags=make_hashtags(b),
                    segments=[SegmentOut(start=s.start, end=s.end, role=s.role) for s in segs])


SAFE_HEADLINES = {
    "live_twitch": ("Here is how this moment played out on stream 😳", "This is exactly how it went down on stream 😭"),
    "file": ("Here is how this whole conversation played out 😳", "This is exactly how the whole thing went down 😭"),
}


def story_fallback(c: CandidateInfo, b: CampaignBrief, d: Optional[Decision], reason: str) -> Optional[Decision]:
    """The selector's answer stayed invalid after one regeneration.

    1. Its segments still make a valid story (only the headline/caption broke a rule): keep the story
       and use a rule-following headline/caption.
    2. Otherwise one continuous 15-25 s piece in the same headline style.  It ends on the selector's
       payoff when it gave one (so its headline still fits); otherwise it
    is the stretch with the most speech around the peak.  The selector's headline, caption and hashtags
    are kept only if each passes the rules on its own; otherwise rule-following fallbacks are used.
    None when no piece of at least the campaign minimum exists.
    """
    from ..story import best_single_window
    from .base import check_decision

    words = [w for s in c.segments for w in s.words]
    end_at = None
    if d is not None and d.segments:
        last_end = max(x.end for x in d.segments)
        if c.win_start < last_end <= c.win_end + 0.05:
            end_at = min(last_end, c.win_end)
    plans: list[tuple[list[SegmentOut], str]] = []
    if d is not None and len(d.segments) >= 2:  # the story may be fine and only the words broke a rule
        plans.append((list(d.segments), f"fallback: rule-following headline/caption ({reason})"))
    seg = best_single_window(c.win_start, c.win_end, words, b.min_s, b.max_s, end_at=end_at, peak=c.peak_t)
    if seg is not None:
        plans.append(([SegmentOut(start=seg.start, end=seg.end, role="payoff")], f"fallback: single segment ({reason})"))
    for segments, note in plans:
        lo, hi = min(x.start for x in segments), max(x.end for x in segments)
        spoken = " ".join(w.text for w in words if lo <= w.start and w.end <= hi
                          and any(x.start <= w.start and w.end <= x.end for x in segments))
        base = Decision(candidate_id=c.id, keep=True, start=lo, end=hi, segments=segments,
                        ref_id=(d.ref_id if d else ""), note=note[:1000])
        hooks = ([d.hook] if d and d.hook else []) + [story_headline(c, b, spoken)] + \
            list(SAFE_HEADLINES["live_twitch" if c.source_mode == "live_twitch" else "file"])
        captions = ([(d.caption, list(d.hashtags))] if d and d.caption else []) + [(make_caption(c, b), make_hashtags(b))]
        for hook in dict.fromkeys(hooks):
            for caption, tags in captions:
                nd, probs = check_decision(base.model_copy(update={"hook": hook, "caption": caption, "hashtags": tags}),
                                           c, b)
                if nd is not None and not probs:
                    return nd
    return None


def heuristic_decisions(cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]) -> list[Decision]:
    ranked = sorted(cands, key=lambda c: (-c.score, c.id))
    decisions = []
    for c in ranked:
        b = briefs[c.campaign]
        if c.is_story:
            decisions.append(heuristic_story_decision(c, b))
            continue
        rng = choose_range(c, b)
        if rng is None:
            decisions.append(Decision(candidate_id=c.id, keep=False))
            continue
        decisions.append(Decision(candidate_id=c.id, keep=True, start=rng[0], end=rng[1],
                                  hook=make_hook(c, b.banned_words), caption=make_caption(c, b), hashtags=make_hashtags(b)))
    return enforce_quota(decisions, cands, briefs)
