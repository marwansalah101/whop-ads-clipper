"""Selection data model, prompt, strict output schema and validation."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..config import CaptionFormat
from ..errors import SelectionError
from ..headline import ALLOWED_EMOJI, headline_problems, normalize_case
from ..story import ROLES, StorySegment, repair_segments, story_range, validate_segments

HOOK_MAX_WORDS = 8
STORY_STYLE = "story"


@dataclass
class CandidateInfo:
    id: int
    campaign: str
    source_mode: str
    edit_style: str
    win_start: float
    win_end: float
    peak_t: Optional[float]
    score: float
    transcript: str  # timestamped text, media-relative
    streamer: Optional[str] = None
    signals: dict = field(default_factory=dict)
    intensity: str = ""      # story candidates: 0-9 per second of chat/audio intensity from win_start
    segments: list = field(default_factory=list)  # transcript Segments (media-relative) for heuristics/refinement

    @property
    def is_story(self) -> bool:
        return self.edit_style == STORY_STYLE


@dataclass
class CampaignBrief:
    name: str
    min_s: float
    max_s: float
    required_tags: list[str]
    required_text: list[str]
    banned_words: list[str]
    remaining_today: int
    extra_hashtags: list[str] = field(default_factory=list)
    preferred_len: Optional[float] = None  # learned target length (already clamped to min_s..max_s)
    people: list[str] = field(default_factory=list)  # real names allowed in headlines
    brief: str = ""
    caption_format: CaptionFormat = field(default_factory=CaptionFormat)
    headline_max_chars: int = 26
    headline_max_lines: int = 3


class SegmentOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float
    end: float
    role: str


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: int
    keep: bool
    start: Optional[float] = None
    end: Optional[float] = None
    hook: str = ""           # story candidates: the on-screen headline
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    segments: list[SegmentOut] = Field(default_factory=list)
    ref_id: str = ""
    # internal (never in the LLM schema): why this decision is a fallback / repaired, and quota deferral
    note: str = ""
    deferred: bool = False

    def story_segments(self) -> list[StorySegment]:
        return [StorySegment(round(x.start, 3), round(x.end, 3), x.role) for x in self.segments]


class BatchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[Decision]


OUTPUT_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["candidate_id", "keep", "start", "end", "hook", "caption", "hashtags", "segments", "ref_id"],
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "keep": {"type": "boolean"},
                    "start": {"type": ["number", "null"]},
                    "end": {"type": ["number", "null"]},
                    "hook": {"type": "string"},
                    "caption": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "segments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["start", "end", "role"],
                            "properties": {
                                "start": {"type": "number"},
                                "end": {"type": "number"},
                                "role": {"type": "string", "enum": list(ROLES)},
                            },
                        },
                    },
                    "ref_id": {"type": "string"},
                },
            },
        }
    },
}


class LLMProvider(ABC):
    """A provider turns a prompt into raw text that should be JSON matching OUTPUT_SCHEMA."""

    name: str = "llm"

    @abstractmethod
    def complete(self, prompt: str, schema: dict) -> str: ...


SYSTEM_INSTRUCTIONS = """You are the editor for a short-form clipping channel that targets a US audience.
You receive candidate moments from approved campaign footage. For EACH candidate decide keep/drop and,
if kept, choose the exact clip range and write the copy.

Rules (violations make the whole answer invalid):
- Output ONLY one JSON object: {"decisions": [...]} with one decision per candidate_id given. No prose.
- start/end are seconds on the candidate's media timeline and must lie inside its [window_start, window_end].
- end - start must be within the campaign's [min_s, max_s] (story candidates: the segment total instead). Start on a clean sentence/beat; end right after the payoff.
- hook: American English, punchy, at most 8 words, no hashtags, no emojis, no ALL-CAPS sentences, no false claims.
- caption: 1-2 short sentences in American English. Include every campaign required_text string verbatim. No hashtags in the caption
  (except a disclosure tag when caption_rules ask for one). Follow the campaign's brief and caption_rules.
- hashtags: 3-8 tags starting with '#', MUST include every campaign required_tags entry exactly.
- Never use any campaign banned_words anywhere.
- Keep every candidate that makes a good, self-contained clip and drop the weak ones; daily volume is handled
  for you (remaining_today is informational).
- For dropped candidates set keep=false, start=null, end=null, hook="", caption="", hashtags=[].
- edit_style is fixed per candidate; write the hook to fit it (wait_for_it: build anticipation; text_theory: a short theory/question shown on screen; punch_in/slowmo_detail: point at the detail).
- For candidates whose edit_style is not "story": segments=[] and ref_id=""."""

STORY_INSTRUCTIONS = """STORY CANDIDATES (edit_style "story"): cut a short story out of a moment window of up to 3 minutes.
- segments: 2-6 pieces [{start, end, role}] in source order, no overlap, each at least 1.2 s, all inside the window.
  Tell setup -> escalation -> payoff; cut dead air and filler between pieces; END on the payoff (punchline/reaction).
  role is one of setup, escalation, action, reaction, payoff, reveal: "reaction" = a face/streamer reacting (zoomed in),
  "action" = what happened on screen, at most one final "reveal" (zoomed out) if it helps.
  The sum of segment lengths must be inside the candidate's story_length_s. Set start = first segment start and
  end = last segment end.
- intensity: chat/audio intensity per second from window_start (0 calm .. 9 peak). Transcript lines start with [seconds].
- hook is the on-screen HEADLINE shown for the whole clip (the 8-word hook limit does not apply):
  who + what + optional twist, 6-16 words, plain American English, must fit 3 short lines (~26 characters each).
  Write it in sentence case (only the first word and real names capitalised), never Title Case.
  Real names ONLY from the campaign's people list or as spoken in the transcript; otherwise "this streamer", "he", "she".
  End with 1-2 emojis from: """ + " ".join(ALLOWED_EMOJI) + """ and no other emojis anywhere.
  At most one ALL-CAPS word. A quote of what was said is allowed: "short quote" + emoji.
  No vague hooks ("wait for it", "you won't believe", "this is crazy", "nobody expected"), no claims the clip doesn't show.
  The headline must describe exactly what the chosen segments show.
- ref_id: id of the style reference you followed, or "" if none was given."""


def caption_rules_text(f: CaptionFormat) -> list[str]:
    out = []
    if f.required_mentions:
        out.append(f"caption must mention {', '.join(f.required_mentions)}")
    if f.disclosure_tag:
        out.append(f"the caption's LAST line must be exactly {f.disclosure_tag!r} (on its own line, right after the "
                   f"caption text)" if f.disclosure_own_line else
                   f"the caption must end with {f.disclosure_tag!r} right after the caption text")
    if f.max_extra_hashtags is not None:
        out.append(f"at most {f.max_extra_hashtags} hashtag(s) besides required_tags")
    return out


def _fmt_rules(b: CampaignBrief) -> dict:
    extra: dict = {"people": b.people} if b.people else {}
    if b.brief:
        extra["brief"] = b.brief[:1500]
    f = b.caption_format
    if caption_rules_text(f):
        extra["caption_rules"] = caption_rules_text(f)
    if f.caption_examples:
        extra["caption_examples (style only, never copy)"] = f.caption_examples[:5]
    if f.hook_examples:
        extra["headline_examples (style only, never copy)"] = f.hook_examples[:5]
    return {**extra,
        "campaign": b.name,
        "min_s": b.min_s,
        "max_s": b.max_s,
        "required_tags": b.required_tags,
        "required_text": b.required_text,
        "banned_words": b.banned_words,
        "remaining_today": b.remaining_today,
        **({"preferred_length_s": b.preferred_len} if b.preferred_len else {}),
    }


def build_prompt(cands: list[CandidateInfo], briefs: dict[str, CampaignBrief], error_feedback: Optional[str] = None,
                 transcript_chars: int = 1500, winners: Optional[list[dict]] = None, losers: Optional[list[dict]] = None,
                 story_chars: int = 4000, style_context: Optional[str] = None) -> str:
    parts = [SYSTEM_INSTRUCTIONS]
    if any(c.is_story for c in cands):
        parts += ["", STORY_INSTRUCTIONS]
        if style_context:
            parts += ["", style_context]
    parts += ["", "CAMPAIGNS:", json.dumps([_fmt_rules(b) for b in briefs.values()], indent=1, ensure_ascii=False)]
    if winners:
        parts += ["", "WHAT PERFORMED BEST on our accounts (learn the pattern, never copy text; campaign rules above still apply):",
                  json.dumps(winners, ensure_ascii=False, indent=1)]
    if losers:
        parts += ["", "WHAT PERFORMED WORST (avoid these patterns):", json.dumps(losers, ensure_ascii=False, indent=1)]
    if any(b.preferred_len for b in briefs.values()):
        parts += ["", "When a campaign has preferred_length_s, aim for about that length (it must still be within min_s..max_s)."]
    parts += ["", "CANDIDATES:"]
    for c in cands:
        item = {
            "candidate_id": c.id,
            "campaign": c.campaign,
            "source": c.source_mode + (f" (streamer {c.streamer})" if c.streamer else ""),
            "edit_style": c.edit_style,
            "window_start": round(c.win_start, 2),
            "window_end": round(c.win_end, 2),
            "peak_at": None if c.peak_t is None else round(c.peak_t, 2),
            "signal_score": round(c.score, 3),
        }
        if c.is_story:
            b = briefs[c.campaign]
            item["story_length_s"] = list(story_range(b.min_s, b.max_s))
            if c.intensity:
                item["intensity"] = c.intensity
        item["transcript"] = c.transcript[:story_chars if c.is_story else transcript_chars]
        parts.append(json.dumps(item, ensure_ascii=False))
    if error_feedback:
        parts += ["", "YOUR PREVIOUS ANSWER WAS REJECTED: " + error_feedback, "Fix every problem and answer again with the full JSON."]
    return "\n".join(parts)


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_output(raw: str) -> BatchOutput:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text.strip()).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(text)
        if not m:
            raise SelectionError("output is not JSON")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise SelectionError(f"output is not valid JSON: {e}") from e
    try:
        return BatchOutput.model_validate(data)
    except ValidationError as e:
        raise SelectionError(f"output does not match schema: {e.errors()[:5]}") from e


def norm_tag(t: str) -> str:
    t = t.strip().replace(" ", "")
    if not t:
        return t
    return t if t.startswith("#") else "#" + t


def contains_banned(text: str, banned: list[str]) -> Optional[str]:
    low = text.lower()
    for b in banned:
        b = b.strip().lower()
        if b and re.search(r"(?<![a-z0-9])" + re.escape(b) + r"(?![a-z0-9])", low):
            return b
    return None


def _plain(transcript: str) -> str:
    return " ".join(re.sub(r"\[\d+(?:\.\d+)?\]\s*", "", transcript).split())


PROBLEM_KINDS = (
    ("headline", ("headline",)),
    ("caption", ("caption", "hashtag", "mention", "disclosure", "banned word", "required text")),
    ("story", ("segment", "total", "window", "role", "overlap", "order", "start/end", "range", "length")),
)


def categorize(problems: list[str]) -> str:
    """'story: total 31.2s outside 15-25s | headline: ...' (candidate prefixes removed)."""
    groups: dict[str, list[str]] = {}
    for prob in problems:
        text = re.sub(r"^candidate \d+:\s*", "", prob)
        kind = next((k for k, keys in PROBLEM_KINDS if any(key in text for key in keys)), "other")
        groups.setdefault(kind, []).append(text)
    return " | ".join(f"{k}: {'; '.join(v)}" for k, v in groups.items())


def caption_problems(caption: str, hashtags: list[str], required_tags: list[str], f: CaptionFormat) -> list[str]:
    """campaign.caption_format rules: mentions, disclosure placement, hashtag budget."""
    probs: list[str] = []
    low = caption.lower()
    for m in f.required_mentions:
        if m.lower() not in low:
            probs.append(f"caption missing required mention {m!r}")
    tag = (f.disclosure_tag or "").strip()
    if tag:
        lines = [ln.strip() for ln in caption.strip().splitlines() if ln.strip()]
        if f.disclosure_own_line:
            if len(lines) < 2 or lines[-1].lower() != tag.lower():
                probs.append(f"disclosure {tag!r} must be on its own line right after the caption text")
            elif any(tag.lower() in ln.lower() for ln in lines[:-1]):
                probs.append(f"disclosure {tag!r} must appear once, on the last line")
        else:
            body = caption.rstrip()
            if not body.lower().endswith(tag.lower()) or not body[: -len(tag)].strip():
                probs.append(f"disclosure {tag!r} must come right after the caption text")
    if f.max_extra_hashtags is not None:
        req = {t.lower() for t in required_tags}
        extra = [t for t in hashtags if t.lower() not in req]
        if len(extra) > f.max_extra_hashtags:
            probs.append(f"{len(extra)} extra hashtags (max {f.max_extra_hashtags} besides the required ones)")
    return probs


def check_decision(d: Decision, c: CandidateInfo, b: CampaignBrief) -> tuple[Optional[Decision], list[str]]:
    """Validate one kept decision. Returns (normalised decision, problems)."""
    p = f"candidate {d.candidate_id}:"
    problems: list[str] = []
    segments: list[SegmentOut] = []
    note = d.note
    if c.is_story:
        segs, fixes = repair_segments(d.story_segments(), c.win_start, c.win_end, b.min_s, b.max_s)
        if fixes:
            note = "; ".join(x for x in (d.note, "repaired: " + ", ".join(dict.fromkeys(fixes))) if x)
        problems += [f"{p} {x}" for x in validate_segments(segs, c.win_start, c.win_end, b.min_s, b.max_s,
                                                           min_segments=1 if d.note.startswith("fallback") else 2)]
        if segs:
            d = d.model_copy(update={"start": segs[0].start, "end": segs[-1].end})
            segments = [SegmentOut(start=s.start, end=s.end, role=s.role) for s in segs]
    if d.start is None or d.end is None:
        return None, problems + [f"{p} kept but start/end missing"]
    if not c.is_story:
        if d.start < c.win_start - 0.05 or d.end > c.win_end + 0.05 or d.end <= d.start:
            problems.append(f"{p} range {d.start}-{d.end} outside window {c.win_start:.2f}-{c.win_end:.2f}")
        dur = d.end - d.start
        if dur < b.min_s - 0.05 or dur > b.max_s + 0.05:
            problems.append(f"{p} length {dur:.1f}s outside {b.min_s}-{b.max_s}s")
    hook = " ".join(d.hook.split())
    if c.is_story and hook:  # LLMs like Title Case; lowercase the ordinary words so only real names stay capitalised
        hook = normalize_case(hook, list(b.people) + ([c.streamer] if c.streamer else []), _plain(c.transcript))
    if not hook:
        problems.append(f"{p} empty {'headline' if c.is_story else 'hook'}")
    elif c.is_story:
        people = list(b.people) + ([c.streamer] if c.streamer else [])
        problems += [f"{p} headline {x}" for x in headline_problems(hook, people, _plain(c.transcript),
                                                                     b.headline_max_chars, b.headline_max_lines)]
    elif len(hook.split()) > HOOK_MAX_WORDS:
        problems.append(f"{p} hook has {len(hook.split())} words (max {HOOK_MAX_WORDS})")
    caption = d.caption.strip()
    if not caption:
        problems.append(f"{p} empty caption")
    for rt in b.required_text:
        if rt.lower() not in caption.lower():
            problems.append(f"{p} caption missing required text {rt!r}")
    tags: list[str] = []
    for t in d.hashtags:
        nt = norm_tag(t)
        if nt and nt.lower() not in {x.lower() for x in tags}:
            tags.append(nt)
    lower_tags = {t.lower() for t in tags}
    for rt in b.required_tags:
        if rt.lower() not in lower_tags:
            problems.append(f"{p} hashtags missing required tag {rt}")
    problems += [f"{p} {x}" for x in caption_problems(caption, tags, b.required_tags, b.caption_format)]
    bad = contains_banned(" ".join([hook, caption, " ".join(tags)]), b.banned_words)
    if bad:
        problems.append(f"{p} uses banned word {bad!r}")
    return Decision(candidate_id=d.candidate_id, keep=True,
                    start=round(max(d.start, c.win_start), 2), end=round(min(d.end, c.win_end), 2),
                    hook=hook, caption=caption, hashtags=tags, segments=segments,
                    ref_id=(d.ref_id or "").strip()[:64], note=note), problems


def validate_partial(out: BatchOutput, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]
                     ) -> tuple[list[Decision], dict[int, list[str]], list[str]]:
    """Per-candidate validation: (valid decisions, problems by candidate id, batch-level problems).

    Valid decisions include keep=False ones; candidates the model forgot are dropped (not an error).
    """
    by_id = {c.id: c for c in cands}
    batch_problems: list[str] = []
    failed: dict[int, list[str]] = {}
    seen: set[int] = set()
    result: list[Decision] = []
    for d in out.decisions:
        c = by_id.get(d.candidate_id)
        if c is None:
            batch_problems.append(f"unknown candidate_id {d.candidate_id}")
            continue
        if d.candidate_id in seen:
            batch_problems.append(f"duplicate decision for candidate {d.candidate_id}")
            continue
        seen.add(d.candidate_id)
        if not d.keep:
            result.append(Decision(candidate_id=d.candidate_id, keep=False))
            continue
        nd, probs = check_decision(d, c, briefs[c.campaign])
        if probs or nd is None:
            failed[d.candidate_id] = probs
        else:
            result.append(nd)
    for c in cands:
        if c.id not in seen:
            result.append(Decision(candidate_id=c.id, keep=False))
    return result, failed, batch_problems


def validate_decisions(out: BatchOutput, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]) -> list[Decision]:
    """Validate and normalise the whole batch. Raises SelectionError listing every problem."""
    result, failed, batch_problems = validate_partial(out, cands, briefs)
    problems = batch_problems + [x for probs in failed.values() for x in probs]
    if problems:
        raise SelectionError("; ".join(problems[:20]))
    return enforce_quota(result, cands, briefs)


def enforce_quota(decisions: list[Decision], cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]) -> list[Decision]:
    by_id = {c.id: c for c in cands}
    used: dict[str, int] = {}
    out = []
    for d in decisions:
        if d.keep:
            camp = by_id[d.candidate_id].campaign
            if used.get(camp, 0) >= briefs[camp].remaining_today:
                # over today's quota: not a quality verdict, the candidate waits for another day
                d = Decision(candidate_id=d.candidate_id, keep=False, deferred=True)
            else:
                used[camp] = used.get(camp, 0) + 1
        out.append(d)
    return out
