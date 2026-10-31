"""Chat-spike detector for live streams (pure logic, wall-clock epoch seconds).

* rate = messages in the last ``chat_window_s`` seconds
* z = (rate - mean) / std of the same windowed rate over the previous ``baseline_s``
* a second is "spiking" when z > ``z_threshold``, the rate is at least ``min_rate`` msg/s and
  at least ``min_ratio`` x the baseline mean rate (guards against Poisson noise in quiet chats)
* spiking seconds within ``merge_s`` of each other merge into one cluster; the
  peak is the highest-z second
* when the cluster closes, audio RMS within +/- ``audio_window_s`` of the peak is
  compared with the rolling median: > ``audio_boost_ratio`` x median multiplies
  the score by ``audio_boost_factor``
* at most ``max_per_hour`` spikes are emitted per rolling hour
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..config import LiveCfg

log = logging.getLogger(__name__)


@dataclass
class Spike:
    peak: float
    score: float
    z: float
    rate: float
    audio_boost: bool
    first: float
    last: float


@dataclass
class _Cluster:
    first: int
    last: int
    peak: int
    z: float
    rate: float
    seconds: list = field(default_factory=list)


class SpikeDetector:
    def __init__(self, cfg: LiveCfg):
        self.cfg = cfg
        self.counts: dict[int, int] = {}
        self.audio: dict[int, float] = {}
        self.cluster: Optional[_Cluster] = None
        self.emitted: deque[float] = deque()
        self.started_at: Optional[int] = None
        self.last_eval: Optional[int] = None
        self.dropped_rate_limited = 0

    def reset(self) -> None:
        self.__init__(self.cfg)

    # -- inputs --------------------------------------------------------------
    def add_message(self, ts: float) -> None:
        s = int(ts)
        if self.started_at is None:
            self.started_at = s
        self.counts[s] = self.counts.get(s, 0) + 1

    def add_audio(self, ts: float, rms: float) -> None:
        self.audio[int(ts)] = float(rms)

    def mark_start(self, ts: float) -> None:
        if self.started_at is None:
            self.started_at = int(ts)

    # -- core ------------------------------------------------------------------
    def zscore(self, t: int) -> tuple[float, float]:
        z, rate, _mean = self.stats(t)
        return z, rate

    def stats(self, t: int) -> tuple[float, float, float]:
        w = self.cfg.chat_window_s
        b = self.cfg.baseline_s
        lo = t - b - w + 1
        arr = np.array([self.counts.get(x, 0) for x in range(lo, t + 1)], dtype=np.float64)
        csum = np.concatenate([[0.0], np.cumsum(arr)])
        sums = csum[w:] - csum[:-w]  # windowed sums ending at lo+w-1 .. t
        cur = sums[-1]
        base = sums[:-w] if len(sums) > w else sums[:-1]
        if self.started_at is not None:
            n_valid = max(0, t - w - max(self.started_at + w - 1, lo + w - 1) + 1)
            base = base[-n_valid:] if n_valid else base[:0]
        if len(base) < 10:
            return 0.0, cur / w, 0.0
        mean = float(base.mean())
        std = max(float(base.std()), 1.0)
        return (cur - mean) / std, cur / w, mean / w

    def poll(self, now: float) -> list["Spike"]:
        """Evaluate every completed second up to ``now`` and return closed spikes."""
        out: list[Spike] = []
        end = int(now) - 1
        if self.started_at is None:
            return out
        start = (self.last_eval + 1) if self.last_eval is not None else end
        for t in range(max(start, end - self.cfg.baseline_s), end + 1):
            if t - self.started_at < self.cfg.min_baseline_s:
                continue
            z, rate, base_rate = self.stats(t)
            if z > self.cfg.z_threshold and rate >= max(self.cfg.min_rate, self.cfg.min_ratio * base_rate):
                c = self.cluster
                if c is not None and t - c.last <= self.cfg.merge_s:
                    c.last = t
                    if z > c.z:
                        c.peak, c.z, c.rate = t, z, rate
                else:
                    if c is not None:
                        sp = self._close(c, now)
                        if sp:
                            out.append(sp)
                    self.cluster = _Cluster(first=t, last=t, peak=t, z=z, rate=rate)
        self.last_eval = end
        c = self.cluster
        if c is not None and now - c.last > self.cfg.merge_s and now >= c.peak + self.cfg.audio_window_s:
            sp = self._close(c, now)
            self.cluster = None
            if sp:
                out.append(sp)
        self._prune(now)
        return out

    def _audio_boost(self, peak: int) -> bool:
        win = [v for t, v in self.audio.items() if abs(t - peak) <= self.cfg.audio_window_s]
        base = [v for t, v in self.audio.items() if peak - self.cfg.baseline_s <= t < peak - self.cfg.audio_window_s]
        if not win or len(base) < 10:
            return False
        med = float(np.median(base))
        return med > 0 and max(win) > self.cfg.audio_boost_ratio * med

    def _close(self, c: _Cluster, now: float) -> Optional[Spike]:
        while self.emitted and now - self.emitted[0] > 3600:
            self.emitted.popleft()
        if len(self.emitted) >= self.cfg.max_per_hour:
            self.dropped_rate_limited += 1
            log.info("spike at %d dropped: max %d/hour reached", c.peak, self.cfg.max_per_hour)
            return None
        boost = self._audio_boost(c.peak)
        score = c.z * (self.cfg.audio_boost_factor if boost else 1.0)
        self.emitted.append(now)
        return Spike(peak=float(c.peak), score=round(score, 3), z=round(c.z, 3), rate=round(c.rate, 3), audio_boost=boost,
                     first=float(c.first), last=float(c.last))

    def _prune(self, now: float) -> None:
        horizon = int(now) - self.cfg.baseline_s - self.cfg.chat_window_s - 120
        if len(self.counts) > 2 * (self.cfg.baseline_s + 200):
            for k in [k for k in self.counts if k < horizon]:
                del self.counts[k]
        if len(self.audio) > 2 * (self.cfg.baseline_s + 200):
            for k in [k for k in self.audio if k < horizon]:
                del self.audio[k]
