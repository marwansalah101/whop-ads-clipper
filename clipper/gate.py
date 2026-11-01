"""Quality gate + dedupe, run on a selected clip before rendering (cheap checks first)."""
from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass
from typing import Callable, Optional

from . import media
from .config import AppConfig, Campaign
from .db import Database, loads
from .ranges import range_duplicate
from .select.base import contains_banned

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9']+")


@dataclass
class GateResult:
    ok: bool
    reason: Optional[str] = None


def norm_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def similarity(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if sm.real_quick_ratio() <= 0.0 or sm.quick_ratio() <= 0.0:
        return 0.0
    return sm.ratio()


def find_duplicate(db: Database, cfg: AppConfig, clip: dict) -> Optional[str]:
    g = cfg.gate
    mine = norm_words(clip["transcript_text"] or "")
    rows = db.all(
        "SELECT id, source_key, abs_start, abs_end, edit_style, transcript_text FROM clips "
        "WHERE id != ? AND status NOT IN ('rejected', 'selected', 'failed')",
        (clip["id"],),
    )
    for r in rows:
        same_src = r["source_key"] == clip["source_key"]
        if same_src and r["edit_style"] == clip["edit_style"] and range_duplicate(
            clip["abs_start"], clip["abs_end"], r["abs_start"], r["abs_end"], g.min_start_shift_s, g.max_range_overlap
        ):
            return f"duplicate of clip {r['id']} (overlapping range, same style)"
        if same_src and r["edit_style"] != clip["edit_style"]:
            continue  # style variants of one moment intentionally share words
        theirs = norm_words(r["transcript_text"] or "")
        if len(mine) >= g.min_words_for_similarity and len(theirs) >= g.min_words_for_similarity:
            sim = similarity(mine, theirs)
            if sim > g.transcript_similarity:
                return f"duplicate of clip {r['id']} (transcript similarity {sim:.2f})"
    return None


def gate_clip(db: Database, cfg: AppConfig, clip: dict, camp: Campaign,
              silence_fn: Callable[..., float] = media.silence_ratio) -> GateResult:
    r = camp.rules
    dur = clip["end"] - clip["start"]
    if dur < r.min_s - 0.05 or dur > r.max_s + 0.05:
        return GateResult(False, f"length {dur:.1f}s outside {r.min_s}-{r.max_s}s")
    hashtags = loads(clip["hashtags_json"], [])
    text_blob = " ".join([clip["transcript_text"] or "", clip["hook"], clip["caption"], " ".join(hashtags)])
    bad = contains_banned(text_blob, r.banned_words)
    if bad:
        return GateResult(False, f"banned word {bad!r}")
    low_tags = {t.lower() for t in hashtags}
    missing = [t for t in r.required_tags if t.lower() not in low_tags]
    if missing:
        return GateResult(False, f"missing required tags {missing}")
    missing_text = [t for t in r.required_text if t.lower() not in clip["caption"].lower()]
    if missing_text:
        return GateResult(False, f"caption missing required text {missing_text}")
    if camp.source_mode == "live_twitch" and clip["word_count"] < cfg.gate.min_words_live:
        return GateResult(False, f"only {clip['word_count']} words (< {cfg.gate.min_words_live})")
    try:
        ratio = silence_fn(clip["media_path"], clip["start"], dur, noise_db=cfg.gate.silence_noise_db)
    except media.MediaError as e:
        return GateResult(False, f"silence check failed: {e}")
    if ratio > cfg.gate.max_silence_ratio:
        return GateResult(False, f"{ratio:.0%} silence")
    dup = find_duplicate(db, cfg, clip)
    if dup:
        return GateResult(False, dup)
    return GateResult(True)
