"""Story editing: a clip is 2-6 segments from one moment window (setup -> escalation -> payoff).

Times are media-relative seconds.  Campaign min_s/max_s always win over the 15-25 s story target.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

from .transcribe import Segment, Word

ROLES = ("setup", "escalation", "action", "reaction", "payoff", "reveal")
STORY_TARGET = (15.0, 25.0)
MIN_SEG_S = 1.2
MAX_SEGMENTS = 6
MIN_SEGMENTS = 2
SNAP_S = 0.08
MOMENT_MAX_S = 180.0


@dataclass
class StorySegment:
    start: float
    end: float
    role: str = "action"
    zoom: float = 1.0
    cx: float = 0.5      # zoom centre (fraction of source width/height)
    cy: float = 0.5

    @property
    def length(self) -> float:
        return self.end - self.start


def segments_to_json(segs: Sequence[StorySegment]) -> str:
    return json.dumps([asdict(s) for s in segs], separators=(",", ":"))


def segments_from_json(s: Optional[str]) -> list[StorySegment]:
    if not s:
        return []
    return [StorySegment(**d) for d in json.loads(s)]


def total_length(segs: Sequence[StorySegment]) -> float:
    return sum(s.length for s in segs)


def story_range(min_s: float, max_s: float) -> tuple[float, float]:
    """15-25 s intersected with the campaign's [min_s, max_s]; campaign wins if they don't overlap."""
    lo, hi = max(STORY_TARGET[0], min_s), min(STORY_TARGET[1], max_s)
    return (lo, hi) if lo <= hi else (min_s, max_s)


def validate_segments(segs: Sequence[StorySegment], win_start: float, win_end: float, min_s: float,
                      max_s: float) -> list[str]:
    probs: list[str] = []
    if not MIN_SEGMENTS <= len(segs) <= MAX_SEGMENTS:
        probs.append(f"{len(segs)} segments (need {MIN_SEGMENTS}-{MAX_SEGMENTS})")
    prev_end = -1e9
    for i, s in enumerate(segs):
        if s.role not in ROLES:
            probs.append(f"segment {i}: role '{s.role}' not in {ROLES}")
        if s.start < win_start - 0.05 or s.end > win_end + 0.05:
            probs.append(f"segment {i}: {s.start:.2f}-{s.end:.2f} outside window {win_start:.2f}-{win_end:.2f}")
        if s.length < MIN_SEG_S - 1e-6:
            probs.append(f"segment {i}: {s.length:.2f}s shorter than {MIN_SEG_S}s")
        if s.start < prev_end - 1e-6:
            probs.append(f"segment {i}: overlaps or is out of source order")
        prev_end = s.end
    lo, hi = story_range(min_s, max_s)
    tot = total_length(segs)
    if not lo - 0.3 <= tot <= hi + 0.3:
        probs.append(f"total {tot:.1f}s outside {lo:.0f}-{hi:.0f}s")
    return probs


# ------------------------------------------------------------------------------ edge refinement
def _words(segs: Sequence[Segment]) -> list[Word]:
    return sorted((w for s in segs for w in s.words), key=lambda w: w.start)


def snap_to_words(t: float, words: Sequence[Word], is_start: bool) -> float:
    """Never cut inside a word: a cut inside [ws, we] moves to ws-80ms (start) or we+80ms (end)."""
    for w in words:
        if w.start < t < w.end:
            return w.start - SNAP_S if is_start else w.end + SNAP_S
    return t


def trim_edges(seg: StorySegment, words: Sequence[Word], energy: Optional[Sequence[float]] = None, hop: float = 0.05,
               offset: float = 0.0) -> StorySegment:
    """Trim leading/trailing silence (energy VAD + words), then snap to word boundaries.

    ``energy`` is an RMS series at ``hop`` seconds starting at media time ``offset``.  Never trims a
    segment below MIN_SEG_S or by more than a third of its length.
    """
    start, end = seg.start, seg.end
    if energy is not None and len(energy):
        i0 = max(0, int((start - offset) / hop))
        i1 = min(len(energy), int(math.ceil((end - offset) / hop)))
        frames = list(energy[i0:i1])
        if frames:
            ordered = sorted(frames)
            thr = max(0.008, 0.35 * ordered[len(ordered) // 2])
            lead = 0
            while lead < len(frames) and frames[lead] < thr:
                lead += 1
            trail = 0
            while trail < len(frames) - lead and frames[len(frames) - 1 - trail] < thr:
                trail += 1
            max_cut = seg.length / 3
            start = min(start + lead * hop, seg.start + max_cut)
            end = max(end - trail * hop, seg.end - max_cut)
    inside = [w for w in words if w.start >= seg.start - 0.01 and w.end <= seg.end + 0.01]
    if inside:  # don't trim into speech
        start = min(start, max(seg.start, inside[0].start - SNAP_S))
        end = max(end, min(seg.end, inside[-1].end + SNAP_S))
    start = snap_to_words(start, words, True)
    end = snap_to_words(end, words, False)
    if end - start < MIN_SEG_S:
        start, end = seg.start, seg.end
    return StorySegment(round(start, 3), round(end, 3), seg.role, seg.zoom, seg.cx, seg.cy)


def refine(segs: Sequence[StorySegment], words: Sequence[Word], energy=None, hop: float = 0.05, offset: float = 0.0,
           win: Optional[tuple[float, float]] = None) -> list[StorySegment]:
    out: list[StorySegment] = []
    for s in segs:
        r = trim_edges(s, words, energy, hop, offset)
        if win:
            r.start, r.end = max(r.start, win[0]), min(r.end, win[1])
        if out and r.start < out[-1].end:  # keep source order, no overlap after snapping
            r.start = out[-1].end
        if r.length >= MIN_SEG_S:
            out.append(r)
    return out


def assign_zoom(segs: Sequence[StorySegment], reaction_zoom: float = 1.3, reveal_zoom: float = 0.85) -> list[StorySegment]:
    for s in segs:
        if s.role == "reaction":
            s.zoom = max(1.25, min(1.4, reaction_zoom))
        elif s.role == "reveal":
            s.zoom = reveal_zoom
        else:
            s.zoom = 1.0
    return list(segs)


# ------------------------------------------------------------------------------ heuristic story
def heuristic_story(win_start: float, win_end: float, peak: Optional[float], transcript: Sequence[Segment],
                    min_s: float, max_s: float) -> list[StorySegment]:
    """No-LLM story: speech chunks around the peak (dead air cut), ending on the payoff."""
    lo, hi = story_range(min_s, max_s)
    target = (lo + hi) / 2
    peak = peak if peak is not None else (win_start + win_end) / 2
    end = min(win_end, peak + max(4.0, target * 0.25))
    start = max(win_start, end - target * 1.6)
    words = [w for w in _words(transcript) if start <= (w.start + w.end) / 2 <= end]
    pieces: list[list[float]] = []
    if words:
        cur = [max(start, words[0].start - 0.2), words[0].end]
        for w in words[1:]:
            if w.start - cur[1] > 0.9:  # dead air: cut it out
                pieces.append(cur)
                cur = [w.start - 0.15, w.end]
            else:
                cur[1] = w.end
        pieces.append(cur)
        pieces[-1][1] = max(pieces[-1][1] + 0.2, min(end, peak + 2.0))
    else:
        pieces = [[start, end]]
    pieces = [[max(win_start, a), min(win_end, b)] for a, b in pieces if b - a >= MIN_SEG_S]
    if not pieces:
        pieces = [[max(win_start, end - target), end]]
    # keep the last pieces (the payoff) until the target length is reached
    chosen, tot = [], 0.0
    for a, b in reversed(pieces):
        if tot >= target or len(chosen) >= MAX_SEGMENTS:
            break
        take = min(b - a, max(MIN_SEG_S, hi - tot))
        chosen.insert(0, [b - take, b])
        tot += take
    if tot < lo:  # stretch the first piece backwards to reach the minimum
        chosen[0][0] = max(win_start, chosen[0][0] - (lo - tot))
    if len(chosen) == 1:  # stories have >= 2 beats: split at the middle word boundary
        a, b = chosen[0]
        mid = (a + b) / 2
        inner = [w for w in words if a + MIN_SEG_S < w.end < b - MIN_SEG_S]
        if inner:
            mid = min(inner, key=lambda w: abs(w.end - mid)).end + 0.02
        chosen = [[a, mid], [mid, b]]
    roles = ["setup"] + ["escalation"] * (len(chosen) - 2) + ["payoff"]
    return [StorySegment(round(a, 3), round(b, 3), r) for (a, b), r in zip(chosen, roles)]


# ------------------------------------------------------------------------------ prompt helpers
def intensity_string(values: Sequence[float]) -> str:
    """0-9 per second, scaled to the window's max (compact for the LLM prompt)."""
    if not values:
        return ""
    mx = max(values) or 1.0
    return "".join(str(min(9, int(round(9 * v / mx)))) for v in values)


def moment_window(peak: float, duration: float, max_s: float = MOMENT_MAX_S, lead: float = 0.65) -> tuple[float, float]:
    w = min(max_s, duration)
    start = max(0.0, min(peak - lead * w, duration - w))
    return round(start, 2), round(start + w, 2)


_QUOTE_SENT = re.compile(r"(?<=[.!?])\s+")


def quote_headline(text: str, emoji: str = "😭") -> Optional[str]:
    """Fallback headline: the most exclamatory short sentence said in the clip, quote format."""
    best = None
    for sent in _QUOTE_SENT.split(" ".join(text.split())):
        n = len(sent.split())
        if 2 <= n <= 12:
            score = (sent.endswith(("!", "?")), -abs(n - 6))
            if best is None or score > best[0]:
                best = (score, sent.strip(" \"'"))
    if best is None:
        return None
    return f"\"{best[1]}\" {emoji}"
