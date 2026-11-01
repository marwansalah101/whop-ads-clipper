"""Rolling segment buffer: streamlink -> ffmpeg segment muxer (10 s .ts), size-capped."""
from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .. import media
from ..config import LiveCfg

log = logging.getLogger(__name__)

SEG_RE = re.compile(r"^seg_(\d{8}-\d{6})\.ts$")


@dataclass
class Seg:
    start: float
    path: Path


def seg_start(name: str) -> Optional[float]:
    m = SEG_RE.match(name)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).timestamp()


class SegmentBuffer:
    def __init__(self, directory: Path, keep_s: float, max_bytes: int, segment_s: float):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_s = keep_s
        self.max_bytes = max_bytes
        self.segment_s = segment_s
        self._dur: dict[str, float] = {}

    def segments(self) -> list[Seg]:
        out = []
        for p in self.dir.glob("seg_*.ts"):
            st = seg_start(p.name)
            if st is not None:
                out.append(Seg(st, p))
        return sorted(out, key=lambda s: s.start)

    def finalized(self, recording: bool) -> list[Seg]:
        segs = self.segments()
        return segs[:-1] if recording and segs else segs

    def duration(self, seg: Seg) -> float:
        key = seg.path.name
        if key not in self._dur:
            try:
                self._dur[key] = media.probe(seg.path, timeout=30).duration or self.segment_s
            except media.MediaError:
                self._dur[key] = 0.0
        return self._dur[key]

    def total_bytes(self) -> int:
        return sum(s.path.stat().st_size for s in self.segments() if s.path.exists())

    def cleanup(self, now: float) -> tuple[int, bool]:
        """Drop segments older than the window; enforce the hard size cap. Returns (deleted, overflowed)."""
        deleted, overflow = 0, False
        segs = self.segments()
        for s in segs[:-1]:  # never delete the one being written
            if s.start < now - self.keep_s - self.segment_s:
                s.path.unlink(missing_ok=True)
                self._dur.pop(s.path.name, None)
                deleted += 1
        segs = self.segments()
        total = sum(s.path.stat().st_size for s in segs if s.path.exists())
        i = 0
        while total > self.max_bytes and i < len(segs) - 1:
            size = segs[i].path.stat().st_size if segs[i].path.exists() else 0
            segs[i].path.unlink(missing_ok=True)
            self._dur.pop(segs[i].path.name, None)
            total -= size
            deleted += 1
            overflow = True
            i += 1
        return deleted, overflow

    def extract(self, t0: float, t1: float, out_path: Path, recording: bool) -> tuple[Optional[Path], float, float]:
        """Copy whole segments covering [t0, t1] into one .ts (starts on a keyframe).

        Returns (path or None, media_start_epoch, coverage 0..1).
        """
        chosen = []
        covered = 0.0
        for s in self.finalized(recording):
            d = self.duration(s)
            if d <= 0:
                continue
            if s.start + d <= t0 or s.start >= t1:
                continue
            chosen.append(s)
            covered += max(0.0, min(s.start + d, t1) - max(s.start, t0))
        coverage = covered / max(1e-6, t1 - t0)
        if not chosen:
            return None, 0.0, 0.0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        concat = "concat:" + "|".join(str(s.path) for s in chosen)
        media.run([media.FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", concat,
                   "-map", "0", "-c", "copy", "-f", "mpegts", str(out_path)], timeout=300)
        return out_path, chosen[0].start, coverage


class SegmentRecorder:
    """streamlink --stdout | ffmpeg -f segment (copy).  Segment names carry UTC wall time."""

    def __init__(self, login: str, out_dir: Path, cfg: LiveCfg, popen: Callable[..., subprocess.Popen] = subprocess.Popen):
        self.login = login
        self.out_dir = Path(out_dir)
        self.cfg = cfg
        self.popen = popen
        self._sl: Optional[subprocess.Popen] = None
        self._ff: Optional[subprocess.Popen] = None
        self.started_at: Optional[float] = None

    def commands(self) -> tuple[list[str], list[str]]:
        from ..proc import tool

        sl = [tool("streamlink"), "--stdout", "--loglevel", "warning",
              "--ringbuffer-size", f"{self.cfg.ringbuffer_mb}M", "--stream-segment-threads", "1",
              *self.cfg.streamlink_args,
              f"https://www.twitch.tv/{self.login}", self.cfg.quality]
        ff = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-fflags", "+genpts", "-i", "pipe:0",
              "-map", "0:v:0?", "-map", "0:a:0?", "-c", "copy", "-f", "segment", "-segment_time", str(self.cfg.segment_s),
              "-segment_format", "mpegts", "-strftime", "1", str(self.out_dir / "seg_%Y%m%d-%H%M%S.ts")]
        return sl, ff

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        sl, ff = self.commands()
        env = {**os.environ, "TZ": "UTC"}
        self._sl = self.popen(sl, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._ff = self.popen(ff, stdin=self._sl.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        if self._sl.stdout is not None:
            try:
                self._sl.stdout.close()  # ffmpeg owns the pipe now
            except Exception:
                pass
        self.started_at = time.time()
        log.info("recorder started for %s (%s)", self.login, self.cfg.quality)

    def running(self) -> bool:
        return bool(self._sl and self._ff and self._sl.poll() is None and self._ff.poll() is None)

    def stop(self) -> None:
        for p in (self._sl, self._ff):
            if p is not None and p.poll() is None:
                p.terminate()
        for p in (self._sl, self._ff):
            if p is not None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        self._sl = self._ff = None
