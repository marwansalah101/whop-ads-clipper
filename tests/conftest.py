"""Offline fixtures: synthetic media via ffmpeg testsrc + sine, fake transcriber, temp config/db."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import pytest
import yaml

from clipper.config import ConfigManager
from clipper.db import Database
from clipper.transcribe import Segment, Word

SCRIPT = ("What just happened here? This is the craziest thing I have ever seen. "
          "Nobody expected the ending to go like that. Wait until you see the next part! "
          "Honestly the whole team was shocked. Look at this detail right here.").split()


def make_video(path: Path, duration: float = 20.0, size: str = "640x360", loud_at: float | None = None,
               audio: bool = True, silent: bool = False, rate: int = 25) -> Path:
    """Synthetic test video. ``loud_at`` adds a 3s loud burst for RMS peaks; scene cut every 5s via color changes."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={duration}"]
    if audio:
        if silent:
            cmd += ["-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono:d={duration}"]
        else:
            vol = "0.15"
            if loud_at is not None:
                vol = f"if(between(t,{loud_at},{loud_at + 3}),0.9,0.15)"
            cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration}"]
            cmd += ["-filter_complex", f"[1:a]volume='{vol}':eval=frame[a]", "-map", "0:v", "-map", "[a]"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", str(rate)]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


class FakeTranscriber:
    """Emits the SCRIPT words evenly spread across the audio duration."""

    def __init__(self, words_per_s: float = 2.5):
        self.words_per_s = words_per_s
        self.calls = 0

    def transcribe(self, wav_path):
        self.calls += 1
        with wave.open(str(wav_path)) as w:
            dur = w.getnframes() / float(w.getframerate())
        n = int(dur * self.words_per_s)
        words, segs, cur = [], [], []
        for i in range(n):
            t = i / self.words_per_s
            word = Word(t, t + 0.3, SCRIPT[i % len(SCRIPT)])
            cur.append(word)
            if word.text.endswith((".", "?", "!")) or len(cur) >= 12:
                segs.append(Segment(cur[0].start, cur[-1].end, " ".join(x.text for x in cur), cur))
                cur = []
        if cur:
            segs.append(Segment(cur[0].start, cur[-1].end, " ".join(x.text for x in cur), cur))
        return segs


BASE_CFG = {
    "llm": {"provider": "heuristic", "batch_interval_min": 30},
    "render": {"preset": "ultrafast", "crf": 30, "timeout_s": 300, "story_preset": "ultrafast", "story_crf": 30},
    "campaigns": [],
}


@pytest.fixture
def tmp_cfg(tmp_path):
    def _make(campaigns=None, **overrides):
        data = yaml.safe_load(yaml.safe_dump(BASE_CFG))
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(data.get(k), dict):
                data[k].update(v)
            else:
                data[k] = v
        data["campaigns"] = campaigns or []
        p = tmp_path / "config.yaml"
        p.write_text(yaml.safe_dump(data))
        return ConfigManager(p, check_every_s=0)

    return _make


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "data" / "clipper.db")
    yield d
    d.close()


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def video60(media_dir):
    return make_video(media_dir / "src60.mp4", duration=60, loud_at=30)


@pytest.fixture(scope="session")
def video_silent(media_dir):
    return make_video(media_dir / "silent.mp4", duration=20, silent=True)


def file_campaign(path, name="trailer", **kw):
    c = {
        "name": name,
        "campaign_url": "https://whop.com/c/trailer",
        "source_mode": "file",
        "source": {"path": str(path)},
        "rate_per_1k": {"youtube": 1.0, "instagram": 1.0},
        "allowed_platforms": ["youtube", "instagram", "tiktok"],
        "rules": {"min_s": 10, "max_s": 20, "required_tags": ["#Trailer"]},
        "max_clips_per_day": 3,
        "max_variants": 4,
    }
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k] = {**c[k], **v}
        else:
            c[k] = v
    return c
