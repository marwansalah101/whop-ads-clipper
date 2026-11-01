"""Weekly / on-demand performance report for Telegram."""
from __future__ import annotations

import statistics
import time
from typing import Callable, Optional

from ..config import AppConfig
from ..db import Database
from ..timeutil import fmt_local
from .score import ScoredPost, compute_scores

LABEL = {"youtube": "YouTube", "instagram": "Instagram"}


def _views(n: float) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else f"{int(n)}"


def _line(p: ScoredPost) -> str:
    f = p.features
    return (f"  {p.score:>5.1f} · {_views(p.views)} views · {f['edit_style']} · {f['clip_len']:.0f}s · "
            f"{f['campaign']} · #{p.post_id} {p.url or ''}")


def breakdown(posts: list[ScoredPost], title: str, key: Callable[[ScoredPost], Optional[str]], min_n: int) -> str:
    groups: dict[str, list[float]] = {}
    for p in posts:
        k = key(p)
        if k is not None:
            groups.setdefault(str(k), []).append(p.score)
    if not groups:
        return f"{title}: no data"
    parts = []
    for k, scores in sorted(groups.items(), key=lambda kv: (-(statistics.mean(kv[1]) if len(kv[1]) >= min_n else -1), kv[0])):
        if len(scores) >= min_n:
            parts.append(f"{k} {statistics.mean(scores):.0f} (n={len(scores)})")
        else:
            parts.append(f"{k}: not enough data (n={len(scores)})")
    return f"{title}: " + " · ".join(parts)


def build_report(db: Database, cfg: AppConfig, now: Optional[float] = None) -> list[str]:
    now = now or time.time()
    scores = compute_scores(db, cfg)
    a = cfg.analytics
    msgs = []
    head = [f"📈 Performance report — {fmt_local(now, cfg.owner.tz)}"]
    for platform, posts in scores.items():
        total = db.scalar("SELECT COUNT(*) FROM posts WHERE platform = ? AND status = 'published'", (platform,)) or 0
        removed = db.scalar("SELECT COUNT(*) FROM posts WHERE platform = ? AND removed_at IS NOT NULL", (platform,)) or 0
        active = a.adapt and len(posts) >= a.min_posts_per_platform
        head.append(f"{LABEL[platform]}: {len(posts)} scored / {total} published"
                    + (f", {removed} removed" if removed else "")
                    + (" · feedback loop ON" if active else f" · feedback loop at {len(posts)}/{a.min_posts_per_platform}"))
    untracked = db.scalar("SELECT COUNT(*) FROM posts WHERE platform = 'tiktok' AND status = 'handoff_sent'") or 0
    head.append(f"TikTok: {untracked} handed off (untracked: manual posts)")
    msgs.append("\n".join(head))
    for platform, posts in scores.items():
        if not posts:
            continue
        lines = [f"🏆 {LABEL[platform]}: top {min(5, len(posts))}"] + [_line(p) for p in posts[:5]]
        if len(posts) > 5:
            lines += [f"🥶 {LABEL[platform]}: bottom {min(5, len(posts) - 5)}"] + [_line(p) for p in posts[-5:][::-1]]
        msgs.append("\n".join(lines))
    pooled = [p for posts in scores.values() for p in posts]
    if pooled:
        n = a.min_group_n
        msgs.append("\n".join([
            "🔍 What works (mean score 0-100, scores are relative within each platform)",
            breakdown(pooled, "Edit style", lambda p: p.features["edit_style"], n),
            breakdown(pooled, "Style ref", lambda p: p.features.get("ref_id"), n),
            breakdown(pooled, "Length", lambda p: p.features["length_bucket"], n),
            breakdown(pooled, "Slot (ET hour)", lambda p: None if p.features["et_hour"] is None else f"{p.features['et_hour']:02d}h", n),
            breakdown(pooled, "Weekday", lambda p: p.features["weekday"], n),
            breakdown(pooled, "Campaign", lambda p: p.features["campaign"], n),
        ]))
    else:
        msgs.append("No post has 24 h of data yet: nothing to score.")
    return msgs
