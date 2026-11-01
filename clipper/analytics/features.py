"""Per-post features used for reporting and adaptation."""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Optional

from ..timeutil import to_local

ET = "America/New_York"
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
LENGTH_BUCKETS = ((0, 20, "<20s"), (20, 35, "20-34s"), (35, 50, "35-49s"), (50, 10_000, "50s+"))
_STOP = set("""the a an and or but so to of in on at for with from by is are was were be been being it its this that these those
i you he she we they me him her us them my your his our their what which who whom whose when where why how all any both each
few more most other some such no nor not only own same than too very can will just don should now just like yeah okay oh
there here then out up down over again about into because if while do does did doing have has had having get got gonna wanna
really right well know think going come came one two lot way thing things""".split())

FEATURE_SQL = (
    "SELECT p.id AS post_id, p.platform, p.url, p.external_id, p.status, p.published_at, p.live_at, p.removed_at, "
    "c.id AS clip_id, c.edit_style, c.hook, c.caption, c.start, c.end, c.transcript_text, c.selector, "
    "c.ref_id, c.segments_json, "
    "k.name AS campaign, k.source_mode FROM posts p JOIN clips c ON c.id = p.clip_id "
    "JOIN campaigns k ON k.id = c.campaign_id"
)


def keywords(text: str, k: int = 5) -> list[str]:
    words = [w for w in re.findall(r"[a-z']{4,}", (text or "").lower()) if w not in _STOP]
    return [w for w, _ in Counter(words).most_common(k)]


def length_bucket(seconds: float) -> str:
    for lo, hi, label in LENGTH_BUCKETS:
        if lo <= seconds < hi:
            return label
    return LENGTH_BUCKETS[-1][2]


def bucket_midpoint(label: str) -> Optional[float]:
    for lo, hi, lab in LENGTH_BUCKETS:
        if lab == label:
            return float(lo + min(hi, 60)) / 2 if hi < 10_000 else 55.0
    return None


def live_ts(row: Any) -> Optional[float]:
    return row["live_at"] or row["published_at"]


def features(row: Any) -> dict:
    ts = live_ts(row)
    et = to_local(ts, ET) if ts else None
    clip_len = float(row["end"] - row["start"])
    keys = row.keys() if hasattr(row, "keys") else row
    segs = json.loads(row["segments_json"]) if "segments_json" in keys and row["segments_json"] else []
    if segs:  # story clips: the length actually shown, not first start..last end
        clip_len = float(sum(s["end"] - s["start"] for s in segs))
    return {
        "platform": row["platform"],
        "campaign": row["campaign"],
        "source_mode": row["source_mode"],
        "edit_style": row["edit_style"],
        "ref_id": (row["ref_id"] if "ref_id" in keys else None) or None,
        "hook": row["hook"],
        "caption_len": len(row["caption"] or ""),
        "clip_len": round(clip_len, 1),
        "length_bucket": length_bucket(clip_len),
        "et_hour": et.hour if et else None,
        "weekday": WEEKDAYS[et.weekday()] if et else None,
        "keywords": keywords(row["transcript_text"]),
        "selector": row["selector"],
    }
