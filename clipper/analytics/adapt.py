"""Feedback loop: learned preferences for edit style, posting slot, clip length and LLM examples.

Only active when ``analytics.adapt`` is on and a platform has ``min_posts_per_platform`` scored
posts; only those platforms' scores are used.  Campaign rules are applied *after* every choice
(allowed styles, min_s/max_s, validation), and every adaptation is logged.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Callable, Optional

from ..config import AppConfig, Rules
from ..db import Database, dumps
from .features import bucket_midpoint
from .score import ScoredPost, compute_scores

log = logging.getLogger(__name__)

PRIOR_N = 3
PRIOR_MEAN = 50.0
SOFTMAX_T = 10.0
_CACHE: dict[str, tuple[float, "Adapter"]] = {}
CACHE_TTL_S = 600


def log_adaptation(db: Database, kind: str, detail: dict, now: Optional[float] = None) -> None:
    db.insert("adaptations", ts=now or time.time(), kind=kind, detail_json=dumps(detail))
    log.info("adaptation %s: %s", kind, detail)


class Adapter:
    def __init__(self, db: Database, cfg: AppConfig, rng: Optional[random.Random] = None):
        self.db = db
        self.cfg = cfg
        self.rng = rng or random.Random()
        self.scores = compute_scores(db, cfg) if cfg.analytics.enabled else {}
        a = cfg.analytics
        self.active_platforms = [p for p, posts in self.scores.items() if len(posts) >= a.min_posts_per_platform]
        self.active = bool(a.adapt and self.active_platforms)
        self.pool: list[ScoredPost] = [p for pl in self.active_platforms for p in self.scores[pl]]

    @classmethod
    def cached(cls, db: Database, cfg: AppConfig, now: Optional[float] = None) -> "Adapter":
        now = now or time.time()
        hit = _CACHE.get(db.path)
        if hit and now - hit[0] < CACHE_TTL_S and hit[1].cfg is cfg:
            return hit[1]
        ad = cls(db, cfg)
        _CACHE[db.path] = (now, ad)
        return ad

    # ------------------------------------------------------------------ helpers
    def group_means(self, key: Callable[[ScoredPost], Optional[object]]) -> dict:
        groups: dict = {}
        for p in self.pool:
            k = key(p)
            if k is not None:
                groups.setdefault(k, []).append(p.score)
        return {k: ((sum(v) + PRIOR_N * PRIOR_MEAN) / (len(v) + PRIOR_N), len(v)) for k, v in groups.items()}

    # ------------------------------------------------------------------ edit style
    def style_order(self, allowed: list[str], context: str = "") -> list[str]:
        """Weighted order (80 % by past score, 20 % uniform exploration) over the campaign's allowed styles."""
        if not self.active or len(allowed) <= 1:
            return list(allowed)
        means = self.group_means(lambda p: p.features["edit_style"])
        remaining, order, picks = list(allowed), [], []
        while remaining:
            if self.rng.random() < self.cfg.analytics.explore_rate:
                choice, how = self.rng.choice(remaining), "explore"
            else:
                # softmax over smoothed mean scores (temperature 10 points): clear winners dominate the 80 %
                weights = [math.exp((means.get(s, (PRIOR_MEAN, 0))[0] - PRIOR_MEAN) / SOFTMAX_T) for s in remaining]
                choice, how = self.rng.choices(remaining, weights=weights, k=1)[0], "exploit"
            remaining.remove(choice)
            order.append(choice)
            picks.append(how)
        log_adaptation(self.db, "style_order", {"context": context, "order": order, "picks": picks,
                                                "means": {s: round(means[s][0], 1) for s in allowed if s in means}})
        return order

    # ------------------------------------------------------------------ clip length
    def length_target(self, rules: Rules, context: str = "") -> Optional[float]:
        if not self.active:
            return None
        means = {k: v for k, v in self.group_means(lambda p: p.features["length_bucket"]).items()
                 if v[1] >= self.cfg.analytics.min_group_n}
        if not means:
            return None
        best = max(means, key=lambda k: means[k][0])
        mid = bucket_midpoint(best)
        if mid is None:
            return None
        target = min(rules.max_s, max(rules.min_s, mid))  # campaign rules always win
        log_adaptation(self.db, "length_target", {"context": context, "bucket": best, "target_s": target,
                                                  "rules": [rules.min_s, rules.max_s]})
        return float(target)

    # ------------------------------------------------------------------ posting slot
    def slot_means(self) -> dict:
        return {h: v for h, v in self.group_means(lambda p: p.features["et_hour"]).items()
                if v[1] >= self.cfg.analytics.min_group_n}

    def should_wait_for_better_slot(self, current_hour: int, later_hours: list[int], decision_key: str) -> tuple[bool, str]:
        """Decide once per (window, hour): wait for a later, better-scoring ET hour or post now."""
        if not self.active:
            return False, "feedback loop inactive"
        prior = self.db.kv_get(decision_key)
        if prior is not None:
            return prior["wait"], prior["reason"]
        means = self.slot_means()
        cur = means.get(current_hour, (PRIOR_MEAN, 0))[0]
        better = [(h, means[h][0]) for h in later_hours if h in means and means[h][0] >= cur + self.cfg.analytics.slot_margin]
        if self.rng.random() < self.cfg.analytics.explore_rate:
            wait, reason = False, "explore: post now"
        elif better:
            h, m = max(better, key=lambda x: x[1])
            wait, reason = True, f"waiting for {h:02d}h ET (score {m:.0f} vs {cur:.0f})"
        else:
            wait, reason = False, f"{current_hour:02d}h ET is the best slot left in this window"
        self.db.kv_set(decision_key, {"wait": wait, "reason": reason})
        log_adaptation(self.db, "slot", {"hour": current_hour, "later": later_hours, "wait": wait, "reason": reason})
        return wait, reason

    # ------------------------------------------------------------------ LLM examples
    def prompt_examples(self, n_win: int = 5, n_lose: int = 3) -> tuple[list[dict], list[dict]]:
        if not self.active:
            return [], []
        ranked = sorted(self.pool, key=lambda p: -p.score)
        def ex(p: ScoredPost) -> dict:
            return {"platform": p.platform, "score": p.score, "edit_style": p.features["edit_style"],
                    **({"ref_id": p.features["ref_id"]} if p.features.get("ref_id") else {}),
                    "hook": p.features["hook"], "length_s": p.features["clip_len"],
                    "caption": (self.db.scalar("SELECT caption FROM clips c JOIN posts p ON p.clip_id = c.id WHERE p.id = ?",
                                               (p.post_id,)) or "")[:160]}
        winners = [ex(p) for p in ranked if p.label == "winner"][:n_win]
        losers = [ex(p) for p in reversed(ranked) if p.label == "loser"][:n_lose]
        if winners or losers:
            log_adaptation(self.db, "prompt_examples", {"winners": [w["hook"] for w in winners],
                                                        "avoid": [l["hook"] for l in losers]})
        return winners, losers
