"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .errors import MediaError

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def run(cmd: Sequence[str], timeout: Optional[float] = None, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    log.debug("run: %s", " ".join(map(str, cmd)))
    try:
        res = subprocess.run(list(map(str, cmd)), capture_output=True, timeout=timeout, input=input_bytes)
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"{cmd[0]} timed out after {timeout}s") from e
    except FileNotFoundError as e:
        raise MediaError(f"{cmd[0]} not found on PATH") from e
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "replace")[-1500:]
        raise MediaError(f"{cmd[0]} exited {res.returncode}: {tail}")
    return res


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


@dataclass
class ProbeInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool
    size_bytes: int


def probe(path: str | Path, timeout: float = 60) -> ProbeInfo:
    res = run(
        [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        timeout=timeout,
    )
    data = json.loads(res.stdout or b"{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(fmt.get("duration") or 0.0)
    if not dur:
        for s in streams:
            if s.get("duration"):
                dur = max(dur, float(s["duration"]))
    fps = 0.0
    if v and v.get("avg_frame_rate") and v["avg_frame_rate"] != "0/0":
        num, _, den = v["avg_frame_rate"].partition("/")
        try:
            fps = float(num) / float(den or 1)
        except (ValueError, ZeroDivisionError):
            fps = 0.0
    return ProbeInfo(
        duration=dur,
        width=int(v.get("width", 0)) if v else 0,
        height=int(v.get("height", 0)) if v else 0,
        fps=fps,
        has_audio=a is not None,
        has_video=v is not None,
        size_bytes=int(fmt.get("size") or Path(path).stat().st_size),
    )


def _ss_args(start: Optional[float], dur: Optional[float]) -> list[str]:
    args: list[str] = []
    if start:
        args += ["-ss", f"{start:.3f}"]
    return args


def extract_wav(src: str | Path, dst: str | Path, start: Optional[float] = None, dur: Optional[float] = None,
                rate: int = 16000, timeout: float = 3600) -> Path:
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    cmd += _ss_args(start, dur)
    cmd += ["-i", str(src)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)]
    run(cmd, timeout=timeout)
    return Path(dst)


def pcm_mono(src: str | Path, start: Optional[float] = None, dur: Optional[float] = None,
             rate: int = 8000, timeout: float = 3600) -> np.ndarray:
    """Decode audio to mono float32 in [-1, 1].  Empty array if there is no audio."""
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error"]
    cmd += _ss_args(start, dur)
    cmd += ["-i", str(src)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    try:
        res = run(cmd, timeout=timeout)
    except MediaError as e:
        if "does not contain any stream" in str(e) or "Output file #0 does not contain" in str(e):
            return np.zeros(0, dtype=np.float32)
        raise
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def rms_series(src: str | Path, hop_s: float = 0.5, start: Optional[float] = None, dur: Optional[float] = None,
               rate: int = 8000) -> np.ndarray:
    """RMS amplitude per ``hop_s`` window (linear, 0..1)."""
    pcm = pcm_mono(src, start=start, dur=dur, rate=rate)
    hop = max(1, int(rate * hop_s))
    n = len(pcm) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = pcm[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)


_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def silence_ratio(src: str | Path, start: float, dur: float, noise_db: float = -35.0, min_silence_s: float = 0.5,
                  timeout: float = 600) -> float:
    """Fraction of [start, start+dur] that is silent (no audio stream => 1.0)."""
    if dur <= 0:
        return 1.0
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
           "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_s}", "-f", "null", "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise MediaError("silencedetect timed out") from e
    err = res.stderr.decode("utf-8", "replace")
    if res.returncode != 0:
        if "matches no streams" in err or "does not contain any stream" in err or "Output file #0 does not contain" in err:
            return 1.0
        raise MediaError(f"silencedetect failed: {err[-800:]}")
    starts = [float(x) for x in _SIL_START.findall(err)]
    ends = [float(x) for x in _SIL_END.findall(err)]
    total = 0.0
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else dur
        total += max(0.0, min(e, dur) - max(s, 0.0))
    return min(1.0, total / dur)


def has_audio(path: str | Path) -> bool:
    try:
        return probe(path).has_audio
    except MediaError:
        return False


def escape_filter_path(p: str | Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument (e.g. ass=...)."""
    s = str(p).replace("\\", "/")
    for ch in ("\\", ":", "'", ",", "[", "]", ";"):
        s = s.replace(ch, "\\" + ch)
    return s
