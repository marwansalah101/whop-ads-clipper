"""Per-post scores (0-100, relative within a platform) and winner/loser labels."""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Optional

from ..config import AppConfig
from ..db import Database
from .collect import TRACKED_PLATFORMS, snapshots
from .features import FEATURE_SQL, features

WEIGHTS = {"r24": 0.3, "r72": 0.3, "engagement": 0.2, "retention": 0.2}


@dataclass
class ScoredPost:
    post_id: int
    platform: str
    url: Optional[str]
    features: dict
    v24: float
    v72: Optional[float]
    views: int
    engagement: Optional[float]
    retention: Optional[float]
    score: float = 0.0
    label: str = ""                  # winner | loser | ""
    parts: dict = field(default_factory=dict)


def views_at(snaps: list[tuple[float, dict]], age: float) -> Optional[float]:
    """Linear interpolation of cumulative views at ``age`` hours; None until a snapshot at/after that age exists."""
    prev_age, prev_v = 0.0, 0.0
    for a, d in snaps:
        v = float(d.get("views") or 0)
        if a >= age:
            if a == prev_age:
                return v
            return prev_v + (v - prev_v) * (age - prev_age) / (a - prev_age)
        prev_age, prev_v = a, v
    return None


def engagement_rate(d: dict) -> Optional[float]:
    views = float(d.get("views") or 0)
    if views <= 0:
        return None
    inter = sum(float(d.get(k) or 0) for k in ("likes", "comments", "shares", "saves"))
    return inter / views


def retention(d: dict, clip_len: float) -> Optional[float]:
    if d.get("avg_watch_s") and clip_len > 0:
        return min(1.5, float(d["avg_watch_s"]) / clip_len)
    if d.get("avg_view_pct"):
        return min(1.5, float(d["avg_view_pct"]) / 100.0)
    return None


def percentile(x: float, values: list[float]) -> float:
    if len(values) <= 1:
        return 0.5
    below = sum(1 for v in values if v < x)
    equal = sum(1 for v in values if v == x)
    return (below + 0.5 * (equal - 1)) / (len(values) - 1)


def compute_scores(db: Database, cfg: AppConfig) -> dict[str, list[ScoredPost]]:
    rows = db.all(FEATURE_SQL + " WHERE p.status = 'published' AND p.removed_at IS NULL")
    by_platform: dict[str, list[ScoredPost]] = {p: [] for p in TRACKED_PLATFORMS}
    for r in rows:
        if r["platform"] not in by_platform:
            continue
        snaps = snapshots(db, r["post_id"])
        v24 = views_at(snaps, 24)
        if v24 is None:
            continue  # not mature yet
        latest = snaps[-1][1]
        f = features(r)
        by_platform[r["platform"]].append(ScoredPost(
            r["post_id"], r["platform"], r["url"], f, v24, views_at(snaps, 72), int(latest.get("views") or 0),
            engagement_rate(latest), retention(latest, f["clip_len"])))
    for platform, posts in by_platform.items():
        if not posts:
            continue
        med24 = statistics.median(p.v24 for p in posts) or None
        with72 = [p.v72 for p in posts if p.v72 is not None]
        med72 = statistics.median(with72) if with72 else None
        comps: dict[str, dict[int, float]] = {k: {} for k in WEIGHTS}
        for p in posts:
            if med24:
                comps["r24"][p.post_id] = p.v24 / med24
            if med72 and p.v72 is not None:
                comps["r72"][p.post_id] = p.v72 / med72
            if p.engagement is not None:
                comps["engagement"][p.post_id] = p.engagement
            if p.retention is not None:
                comps["retention"][p.post_id] = p.retention
        for p in posts:
            num = den = 0.0
            for k, w in WEIGHTS.items():
                if p.post_id in comps[k]:
                    pct = percentile(comps[k][p.post_id], list(comps[k].values()))
                    p.parts[k] = round(comps[k][p.post_id], 4)
                    num += w * pct
                    den += w
            p.score = round(100 * num / den, 1) if den else 50.0
        n = len(posts)
        if n >= 5:
            k = max(1, math.ceil(n * cfg.analytics.winner_pct))
            ranked = sorted(posts, key=lambda p: (-p.score, p.post_id))
            for p in ranked[:k]:
                p.label = "winner"
            for p in ranked[-k:]:
                p.label = "loser" if not p.label else p.label
        posts.sort(key=lambda p: (-p.score, p.post_id))
    return by_platform
