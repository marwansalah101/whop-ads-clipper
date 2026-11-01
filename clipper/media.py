"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .errors import MediaError

log = logging.getLogger(__name__)

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


def run(cmd: Sequence[str], timeout: Optional[float] = None, input_bytes: Optional[bytes] = None,
        on_line=None) -> subprocess.CompletedProcess:
    """Tracked (interruptible on shutdown) subprocess; raises MediaError on failure."""
    from . import proc

    log.debug("run: %s", " ".join(map(str, cmd)))
    try:
        res = proc.run(cmd, timeout=timeout, input_bytes=input_bytes, on_line=on_line)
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
               rate: int = 8000, timeout: float = 7200) -> np.ndarray:
    """RMS amplitude per ``hop_s`` window (linear, 0..1).

    Streams ffmpeg's PCM output block by block, so memory stays O(number of hops) even for
    multi-hour sources (a 2 h podcast decoded at once would need ~1 GB as float64).
    """
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error"]
    cmd += _ss_args(start, dur)
    cmd += ["-i", str(src)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    hop = max(1, int(rate * hop_s))
    block_bytes = hop * 2 * 64  # 64 hops per read
    out: list[float] = []
    carry = b""
    deadline = time.monotonic() + timeout
    from . import proc as procmod

    try:
        proc = procmod.popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise MediaError(f"{FFMPEG} not found on PATH") from e
    assert proc.stdout is not None
    try:
        while True:
            chunk = proc.stdout.read(block_bytes)
            if not chunk:
                break
            buf = carry + chunk
            n = len(buf) // (hop * 2)
            if n:
                frames = np.frombuffer(buf[: n * hop * 2], dtype=np.int16).astype(np.float32).reshape(n, hop) / 32768.0
                out.extend(np.sqrt(np.mean(frames * frames, axis=1)).tolist())
            carry = buf[n * hop * 2:]
            if time.monotonic() > deadline:
                proc.kill()
                raise MediaError("rms decode timed out")
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        procmod._forget(proc)
    if rc != 0 and procmod.shutdown_requested():
        raise procmod.Interrupted("rms decode stopped for shutdown")
    if rc != 0:
        if "does not contain any stream" in err or "Output file #0 does not contain" in err or "matches no streams" in err:
            return np.zeros(0, dtype=np.float32)
        raise MediaError(f"ffmpeg rms decode exited {rc}: {err[-800:]}")
    return np.asarray(out, dtype=np.float32)


_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def motion_series(src: str | Path, start: float, dur: float, fps: int = 10, width: int = 160,
                  timeout: float = 120) -> tuple[np.ndarray, np.ndarray]:
    """(times, motion) for ``[start, start+dur]``: mean absolute grey-level change (0-255) between
    consecutive frames at ``width`` px / ``fps``; ``times`` are the later frame of each pair (media time)."""
    if dur <= 0:
        return np.zeros(0), np.zeros(0)
    height = max(2, int(round(width * 9 / 16 / 2)) * 2)
    res = run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t",
               f"{dur:.3f}", "-i", str(src), "-an", "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray",
               "-f", "rawvideo", "-"], timeout=timeout)
    frame = width * height
    data = np.frombuffer(res.stdout, dtype=np.uint8)
    n = len(data) // frame
    if n < 2:
        return np.zeros(0), np.zeros(0)
    frames = data[: n * frame].reshape(n, frame).astype(np.int16)
    motion = np.abs(np.diff(frames, axis=0)).mean(axis=1)
    times = max(0.0, start) + np.arange(1, n) / fps
    return times, motion


def silence_ratio(src: str | Path, start: float, dur: float, noise_db: float = -35.0, min_silence_s: float = 0.5,
                  timeout: float = 600) -> float:
    """Fraction of [start, start+dur] that is silent (no audio stream => 1.0)."""
    if dur <= 0:
        return 1.0
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
           "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_s}", "-f", "null", "-"]
    from . import proc

    try:
        res = proc.run(cmd, timeout=timeout)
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
