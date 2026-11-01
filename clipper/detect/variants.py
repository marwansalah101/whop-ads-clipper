"""File-mode candidate generation.

Signals (scene cuts, audio RMS peaks, transcript segments) are fused into a
per-``hop`` interest score.  Peaks of that score become clip windows snapped to
sentence / scene boundaries, and each window is expanded into distinct variants
that differ by >= ``min_start_shift_s`` start or by edit style.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from ..config import GateCfg, Rules
from ..ranges import range_duplicate
from ..transcribe import Segment
from .audio import find_peaks, smooth, to_db, zscore

HOOKY = re.compile(
    r"\b(what|why|how|never|crazy|insane|secret|wait|look|watch|no way|oh my|holy|wow|unbelievable|truth|actually|nobody|everyone)\b",
    re.I,
)

# Where the peak should sit inside the clip, per style (fraction of length).
LEAD_FRAC = {"standard": 0.35, "punch_in": 0.35, "wait_for_it": 0.65, "text_theory": 0.3, "slowmo_detail": 0.45}


@dataclass
class VariantSpec:
    start: float
    end: float
    peak: float
    score: float
    style: str
    signals: dict = field(default_factory=dict)


def _fit(arr: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    m = min(n, len(arr))
    out[:m] = arr[:m]
    return out


def score_timeline(duration: float, hop: float, rms: np.ndarray, cuts: Iterable[float],
                   segments: list[Segment]) -> np.ndarray:
    n = max(1, int(math.ceil(duration / hop)))
    audio = zscore(smooth(_fit(to_db(rms) if len(rms) else np.zeros(0), n), max(1, int(2 / hop))))
    cut_arr = np.zeros(n)
    for c in cuts:
        i = int(c / hop)
        if 0 <= i < n:
            cut_arr[i] += 1
    cut_score = zscore(smooth(cut_arr, max(1, int(4 / hop))))
    speech = np.zeros(n)
    emph = np.zeros(n)
    for s in segments:
        for w in s.words:
            i = int(((w.start + w.end) / 2) / hop)
            if 0 <= i < n:
                speech[i] += 1
                if w.text.endswith(("!", "?")) or HOOKY.search(w.text):
                    emph[i] += 1
    speech_score = zscore(smooth(speech, max(1, int(3 / hop))))
    emph_score = smooth(emph, max(1, int(3 / hop)))
    return 0.5 * audio + 0.25 * cut_score + 0.25 * speech_score + 0.3 * emph_score


def target_length(rules: Rules, preferred: Optional[float] = None) -> float:
    """Default 30 s, or a learned preference; campaign min_s/max_s always win."""
    base = 30.0 if preferred is None else float(preferred)
    return float(min(rules.max_s, max(rules.min_s, base)))


def _nearest(points: list[float], t: float, lo: float, hi: float) -> Optional[float]:
    best = None
    for p in points:
        if lo <= p <= hi and (best is None or abs(p - t) < abs(best - t)):
            best = p
    return best


def choose_window(peak: float, duration: float, rules: Rules, cuts: list[float], segments: list[Segment],
                  style: str = "standard", shift: float = 0.0, preferred_len: Optional[float] = None) -> Optional[tuple[float, float]]:
    if duration < rules.min_s:
        return None
    length = min(target_length(rules, preferred_len), duration)
    lead = LEAD_FRAC.get(style, 0.35) * length
    start = peak - lead + shift
    seg_starts = [s.start for s in segments]
    seg_ends = [s.end for s in segments]
    snap = _nearest(seg_starts + list(cuts), start, start - 4.0, start + 2.0)
    if snap is not None and snap < peak - 1.0:
        start = snap
    start = max(0.0, min(start, duration - length))
    end = start + length
    snap_end = _nearest(seg_ends, end, end - 3.0, end + 3.0)
    if snap_end is not None:
        end = snap_end
    end = min(end, duration)
    if end - start < rules.min_s:
        end = min(duration, start + rules.min_s)
        start = max(0.0, end - rules.min_s) if end - start < rules.min_s else start
    if end - start > rules.max_s:
        end = start + rules.max_s
    if end - start < rules.min_s - 1e-6:
        return None
    return round(start, 2), round(end, 2)


def generate_variants(duration: float, rms: np.ndarray, hop: float, cuts: list[float], segments: list[Segment],
                      rules: Rules, styles: list[str], max_variants: int, gate: GateCfg,
                      existing: Iterable[tuple[float, float, str]] = (), preferred_len: Optional[float] = None) -> list[VariantSpec]:
    """Produce up to ``max_variants`` distinct variants (minus ``existing``)."""
    existing = list(existing)
    budget = max_variants - len(existing)
    if budget <= 0 or duration < rules.min_s:
        return []
    styles = styles or ["standard"]
    score = score_timeline(duration, hop, rms, cuts, segments)
    length = target_length(rules, preferred_len)
    peaks = find_peaks(score, hop, min_distance_s=max(5.0, length * 0.6), top_k=max(4, max_variants * 2))
    if not peaks:
        return []
    accepted: list[VariantSpec] = []
    taken: list[tuple[float, float, str]] = list(existing)

    def ok(start: float, end: float, style: str) -> bool:
        for (s0, s1, st) in taken:
            if st == style and range_duplicate(start, end, s0, s1, gate.min_start_shift_s, gate.max_range_overlap):
                return False
            if st == style and abs(s0 - start) < 0.01 and abs(s1 - end) < 0.01:
                return False
        return True

    # Round r gives each peak a different style, and from round len(styles)
    # onwards a shifted start, so variants are distinct by style OR start.
    shifts = [0.0, -max(gate.min_start_shift_s * 2, length * 0.3), max(gate.min_start_shift_s * 2, length * 0.3)]
    max_rounds = len(styles) * len(shifts)
    for r in range(max_rounds):
        shift = shifts[r // len(styles)]
        for i, (peak, val) in enumerate(peaks):
            if len(accepted) >= budget:
                return accepted
            style = styles[(i + r) % len(styles)]
            win = choose_window(peak, duration, rules, cuts, segments, style=style, shift=shift, preferred_len=preferred_len)
            if win is None:
                continue
            start, end = win
            if not (start <= peak <= end):
                peak_in = min(max(peak, start + 1.0), end - 1.0)
            else:
                peak_in = peak
            if not ok(start, end, style):
                continue
            taken.append((start, end, style))
            accepted.append(VariantSpec(start, end, round(peak_in, 2), round(val, 3), style,
                                        {"round": r, "shift": shift, "peak_score": round(val, 3)}))
    return accepted


def story_target(duration: float, max_variants: int, every_min: float) -> int:
    """How many story moments a source should get: ~1 per ``every_min`` minutes, at least max_variants."""
    return max(max_variants, int(math.ceil(duration / (every_min * 60.0))))


def story_moments(duration: float, rms: np.ndarray, hop: float, cuts: list[float], segments: list[Segment],
                  max_moments: int, existing_peaks: Iterable[float] = (), min_gap_s: float = 60.0,
                  window_s: float = 180.0, bucket_s: Optional[float] = None) -> list[VariantSpec]:
    """Story candidates: strong moments >= ``min_gap_s`` apart, each a window of up to ``window_s``
    (setup before the peak, payoff after) with a per-second intensity string.

    With ``bucket_s`` the source is cut into stretches of that length and the best moment of each
    stretch is taken first (so a 3 h VOD is covered end to end, not just its loudest half hour);
    stretches with no speech and below-average signal are skipped.  Remaining slots go to the
    strongest moments overall.
    """
    from ..story import intensity_string, moment_window

    if max_moments <= 0 or duration <= 0:
        return []
    score = score_timeline(duration, hop, rms, cuts, segments)
    existing = list(existing_peaks)
    peaks = find_peaks(score, hop, min_distance_s=min_gap_s,
                       top_k=max(max_moments * 4, int(duration / min_gap_s) + 1) + len(existing))
    word_times = sorted((w.start for s in segments for w in s.words)) or sorted(s.start for s in segments)

    def speech_near(t: float, half: float = 45.0) -> int:
        import bisect

        return bisect.bisect_right(word_times, t + half) - bisect.bisect_left(word_times, t - half)

    order: list[tuple[float, float]] = []
    if bucket_s and duration > bucket_s * 1.5:
        n_buckets = int(math.ceil(duration / bucket_s))
        firsts = []
        for b in range(n_buckets):
            lo_t, hi_t = b * bucket_s, (b + 1) * bucket_s
            inside = [(p, v) for p, v in peaks if lo_t <= p < hi_t]
            if not inside:
                continue
            p, v = max(inside, key=lambda pv: pv[1])
            if v < 0 and speech_near(p) == 0:
                continue  # dead stretch (silence, no talking): don't force a candidate
            firsts.append((p, v))
        order = sorted(firsts, key=lambda pv: -pv[1])
    order += [pv for pv in peaks if pv not in order]
    out: list[VariantSpec] = []
    lvl = np.maximum(to_db(rms), -60.0) if len(rms) else np.zeros(0)
    per_s = int(round(1.0 / hop)) or 1
    for peak, val in order:
        if len(out) >= max_moments:
            break
        if any(abs(peak - p) < min_gap_s for p in existing):
            continue
        w0, w1 = moment_window(peak, duration, window_s)
        secs = []
        for t in range(int(w0), int(math.ceil(w1))):
            chunk = lvl[t * per_s:(t + 1) * per_s]
            secs.append(float(chunk.mean()) if len(chunk) else 0.0)
        lo = min(secs) if secs else 0.0
        intensity = intensity_string([v - lo for v in secs])
        out.append(VariantSpec(w0, w1, round(peak, 2), float(val), "story",
                               {"intensity": intensity, "moment_peak": round(peak, 2)}))
        existing.append(peak)
    return out
