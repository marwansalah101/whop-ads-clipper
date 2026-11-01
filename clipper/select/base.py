"""Selection data model, prompt, strict output schema and validation."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..errors import SelectionError

HOOK_MAX_WORDS = 8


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


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: int
    keep: bool
    start: Optional[float] = None
    end: Optional[float] = None
    hook: str = ""
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)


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
                "required": ["candidate_id", "keep", "start", "end", "hook", "caption", "hashtags"],
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "keep": {"type": "boolean"},
                    "start": {"type": ["number", "null"]},
                    "end": {"type": ["number", "null"]},
                    "hook": {"type": "string"},
                    "caption": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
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
- end - start must be within the campaign's [min_s, max_s]. Start on a clean sentence/beat; end right after the payoff.
- hook: American English, punchy, at most 8 words, no hashtags, no emojis, no ALL-CAPS sentences, no false claims.
- caption: 1-2 short sentences in American English. Include every campaign required_text string verbatim. No hashtags in the caption.
- hashtags: 3-8 tags starting with '#', MUST include every campaign required_tags entry exactly.
- Never use any campaign banned_words anywhere.
- Keep at most remaining_today candidates per campaign; prefer the strongest, most self-contained moments.
- For dropped candidates set keep=false, start=null, end=null, hook="", caption="", hashtags=[].
- edit_style is fixed per candidate; write the hook to fit it (wait_for_it: build anticipation; text_theory: a short theory/question shown on screen; punch_in/slowmo_detail: point at the detail)."""


def _fmt_rules(b: CampaignBrief) -> dict:
    return {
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
                 transcript_chars: int = 1500, winners: Optional[list[dict]] = None, losers: Optional[list[dict]] = None) -> str:
    parts = [SYSTEM_INSTRUCTIONS, "", "CAMPAIGNS:", json.dumps([_fmt_rules(b) for b in briefs.values()], indent=1)]
    if winners:
        parts += ["", "WHAT PERFORMED BEST on our accounts (learn the pattern, never copy text; campaign rules above still apply):",
                  json.dumps(winners, ensure_ascii=False, indent=1)]
    if losers:
        parts += ["", "WHAT PERFORMED WORST (avoid these patterns):", json.dumps(losers, ensure_ascii=False, indent=1)]
    if any(b.preferred_len for b in briefs.values()):
        parts += ["", "When a campaign has preferred_length_s, aim for about that length (it must still be within min_s..max_s)."]
    parts += ["", "CANDIDATES:"]
    for c in cands:
        parts.append(json.dumps({
            "candidate_id": c.id,
            "campaign": c.campaign,
            "source": c.source_mode + (f" (streamer {c.streamer})" if c.streamer else ""),
            "edit_style": c.edit_style,
            "window_start": round(c.win_start, 2),
            "window_end": round(c.win_end, 2),
            "peak_at": None if c.peak_t is None else round(c.peak_t, 2),
            "signal_score": round(c.score, 3),
            "transcript": c.transcript[:transcript_chars],
        }, ensure_ascii=False))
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


def validate_decisions(out: BatchOutput, cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]) -> list[Decision]:
    """Validate and normalise. Raises SelectionError listing every problem."""
    by_id = {c.id: c for c in cands}
    problems: list[str] = []
    seen: set[int] = set()
    result: list[Decision] = []
    for d in out.decisions:
        c = by_id.get(d.candidate_id)
        if c is None:
            problems.append(f"unknown candidate_id {d.candidate_id}")
            continue
        if d.candidate_id in seen:
            problems.append(f"duplicate decision for candidate {d.candidate_id}")
            continue
        seen.add(d.candidate_id)
        if not d.keep:
            result.append(Decision(candidate_id=d.candidate_id, keep=False))
            continue
        b = briefs[c.campaign]
        p = f"candidate {d.candidate_id}:"
        if d.start is None or d.end is None:
            problems.append(f"{p} kept but start/end missing")
            continue
        if d.start < c.win_start - 0.05 or d.end > c.win_end + 0.05 or d.end <= d.start:
            problems.append(f"{p} range {d.start}-{d.end} outside window {c.win_start:.2f}-{c.win_end:.2f}")
        dur = d.end - d.start
        if dur < b.min_s - 0.05 or dur > b.max_s + 0.05:
            problems.append(f"{p} length {dur:.1f}s outside {b.min_s}-{b.max_s}s")
        hook = " ".join(d.hook.split())
        if not hook:
            problems.append(f"{p} empty hook")
        elif len(hook.split()) > HOOK_MAX_WORDS:
            problems.append(f"{p} hook has {len(hook.split())} words (max {HOOK_MAX_WORDS})")
        caption = d.caption.strip()
        if not caption:
            problems.append(f"{p} empty caption")
        for rt in b.required_text:
            if rt.lower() not in caption.lower():
                problems.append(f"{p} caption missing required text {rt!r}")
        tags = []
        for t in d.hashtags:
            nt = norm_tag(t)
            if nt and nt.lower() not in {x.lower() for x in tags}:
                tags.append(nt)
        lower_tags = {t.lower() for t in tags}
        for rt in b.required_tags:
            if rt.lower() not in lower_tags:
                problems.append(f"{p} hashtags missing required tag {rt}")
        bad = contains_banned(" ".join([hook, caption, " ".join(tags)]), b.banned_words)
        if bad:
            problems.append(f"{p} uses banned word {bad!r}")
        result.append(Decision(candidate_id=d.candidate_id, keep=True,
                               start=round(max(d.start, c.win_start), 2), end=round(min(d.end, c.win_end), 2),
                               hook=hook, caption=caption, hashtags=tags))
    if problems:
        raise SelectionError("; ".join(problems[:20]))
    # candidates the model forgot are dropped (not an error)
    for c in cands:
        if c.id not in seen:
            result.append(Decision(candidate_id=c.id, keep=False))
    return enforce_quota(result, cands, briefs)


def enforce_quota(decisions: list[Decision], cands: list[CandidateInfo], briefs: dict[str, CampaignBrief]) -> list[Decision]:
    by_id = {c.id: c for c in cands}
    used: dict[str, int] = {}
    out = []
    for d in decisions:
        if d.keep:
            camp = by_id[d.candidate_id].campaign
            if used.get(camp, 0) >= briefs[camp].remaining_today:
                d = Decision(candidate_id=d.candidate_id, keep=False)
            else:
                used[camp] = used.get(camp, 0) + 1
        out.append(d)
    return out
