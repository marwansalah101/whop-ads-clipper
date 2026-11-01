"""faster-whisper transcription (base.en, int8, word timestamps, one job at a time)."""
from __future__ import annotations

import ctypes
import gc
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from . import media
from .config import TranscribeCfg
from .heavy import heavy_job

log = logging.getLogger(__name__)


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


class Transcriber(Protocol):
    def transcribe(self, wav_path: str | Path) -> list[Segment]: ...


_JOB_LOCK = threading.Lock()  # one transcription job at a time per process


def _release_memory() -> None:
    gc.collect()
    try:  # hand freed heap pages back to the OS (glibc)
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def load_wav_16k(path: str | Path):
    """16 kHz mono 16-bit PCM wav -> float32 numpy array, or None if the file is in any other format.

    faster-whisper accepts arrays directly, so the audio never goes through ``av.open`` (PyAV API
    changes, e.g. av 19 dropping ``metadata_errors``, can't break transcription).
    """
    import wave

    import numpy as np

    try:
        with wave.open(str(path), "rb") as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return None
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError):
        return None
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


class WhisperTranscriber:
    """In-process faster-whisper.  With ``release_after_job`` the model is loaded per job and freed after."""

    def __init__(self, cfg: TranscribeCfg, download_root: Optional[str] = None, release_after_job: bool = False):
        self.cfg = cfg
        self.download_root = download_root
        self.release_after_job = release_after_job
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # heavy import

            log.info("loading whisper model %s (%s, %d threads)", self.cfg.model, self.cfg.compute_type, self.cfg.threads)
            self._model = WhisperModel(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
                cpu_threads=self.cfg.threads,
                num_workers=1,
                download_root=self.download_root,
            )
        return self._model

    def release(self) -> None:
        if self._model is not None:
            self._model = None
            _release_memory()

    def _transcribe_loaded(self, wav_path: str | Path) -> list[Segment]:
        model = self._load()
        audio = load_wav_16k(wav_path)  # our own 16 kHz mono wav: skip PyAV decoding entirely
        segments, _info = model.transcribe(
            audio if audio is not None else str(wav_path),
            language=self.cfg.language,
            word_timestamps=True,
            vad_filter=self.cfg.vad_filter,
            beam_size=1,
            condition_on_previous_text=False,
        )
        out: list[Segment] = []
        for s in segments:  # generator: decoding happens here
            words = [Word(float(w.start), float(w.end), w.word.strip(), float(w.probability)) for w in (s.words or [])]
            out.append(Segment(float(s.start), float(s.end), s.text.strip(), [w for w in words if w.text]))
        return out

    def transcribe(self, wav_path: str | Path) -> list[Segment]:
        return self.transcribe_chunks([(wav_path, 0.0)])

    def transcribe_chunks(self, chunks: list[tuple[str | Path, float]]) -> list[Segment]:
        with _JOB_LOCK:
            try:
                out: list[Segment] = []
                for wav, offset in chunks:
                    segs = self._transcribe_loaded(wav)
                    out += shift_segments(segs, offset) if offset else segs
                return out
            finally:
                if self.release_after_job:
                    self.release()


class SubprocessWhisperTranscriber:
    """Runs each job in a fresh ``python -m clipper.whisper_job`` process (model freed on exit)."""

    def __init__(self, cfg: TranscribeCfg, download_root: Optional[str] = None, engine: str = "faster_whisper",
                 python: str = sys.executable):
        self.cfg = cfg
        self.download_root = download_root
        self.engine = engine
        self.python = python
        self.last_peak_mb: Optional[float] = None

    def transcribe(self, wav_path: str | Path) -> list[Segment]:
        return self.transcribe_chunks([(wav_path, 0.0)])

    def transcribe_chunks(self, chunks: list[tuple[str | Path, float]]) -> list[Segment]:
        with _JOB_LOCK, tempfile.TemporaryDirectory(prefix="clipper-whisper-") as td:
            out = Path(td) / "result.json"
            cmd = [self.python, "-m", "clipper.whisper_job", "--out", str(out), "--model", self.cfg.model,
                   "--compute-type", self.cfg.compute_type, "--device", self.cfg.device, "--threads", str(self.cfg.threads),
                   "--language", self.cfg.language, "--engine", self.engine]
            if not self.cfg.vad_filter:
                cmd.append("--no-vad")
            if self.download_root:
                cmd += ["--download-root", str(self.download_root)]
            for wav, offset in chunks:
                cmd += ["--wav", str(wav), "--offset", f"{offset:.3f}"]
            env = dict(os.environ)
            pkg_root = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            t0 = time.monotonic()
            from . import proc as procmod

            proc = procmod.popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)
            try:
                _, err = proc.communicate(timeout=self.cfg.timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"whisper job timed out after {self.cfg.timeout_s}s") from None
            finally:
                procmod._forget(proc)
            if proc.returncode != 0 and procmod.shutdown_requested():
                raise procmod.Interrupted("whisper job stopped for shutdown")
            if proc.returncode != 0:
                tail = (err or b"").decode("utf-8", "replace").strip()[-800:]
                if proc.returncode < 0:
                    tail = f"killed by signal {-proc.returncode} (out of memory?) {tail}"
                raise RuntimeError(f"whisper job failed ({proc.returncode}): {tail}")
            data = json.loads(out.read_text())
        self.last_peak_mb = float(data.get("peak_rss_mb", 0.0))
        log.info("whisper job: %d chunk(s) in %.1fs, peak RSS %.0f MB", len(chunks), time.monotonic() - t0, self.last_peak_mb)
        return [Segment(d["start"], d["end"], d["text"], [Word(**w) for w in d.get("words", [])]) for d in data["segments"]]


def make_transcriber(cfg: TranscribeCfg, download_root: Optional[str] = None) -> Transcriber:
    if cfg.isolation == "inprocess":
        return WhisperTranscriber(cfg, download_root=download_root, release_after_job=True)
    return SubprocessWhisperTranscriber(cfg, download_root=download_root)


def transcribe_media(transcriber: Transcriber, media_path: str | Path, start: float = 0.0,
                     dur: Optional[float] = None, workdir: Optional[str | Path] = None,
                     chunk_s: float = 600.0) -> list[Segment]:
    """Transcribe ``[start, start+dur]`` of a media file; times are media-relative.

    Long ranges are cut into ``chunk_s`` wav chunks so the decoded audio held by whisper stays
    bounded; the whole job holds the heavy-job lock (never overlaps a render).
    """
    if dur is None:
        dur = max(0.0, media.probe(media_path).duration - start)
    n = max(1, int(math.ceil(dur / chunk_s))) if dur > chunk_s else 1
    step = dur / n
    with heavy_job("transcribe"), tempfile.TemporaryDirectory(dir=workdir) as td:
        chunks: list[tuple[str | Path, float]] = []
        for i in range(n):
            c0 = start + i * step
            wav = Path(td) / f"audio{i:03d}.wav"
            media.extract_wav(media_path, wav, start=c0 or None, dur=step if n > 1 else (dur or None))
            chunks.append((wav, c0))
        if hasattr(transcriber, "transcribe_chunks"):
            return transcriber.transcribe_chunks(chunks)  # type: ignore[attr-defined]
        out: list[Segment] = []
        for wav, c0 in chunks:
            segs = transcriber.transcribe(wav)
            out += shift_segments(segs, c0) if c0 else segs
        return out


def shift_segments(segs: list[Segment], offset: float) -> list[Segment]:
    return [
        Segment(s.start + offset, s.end + offset, s.text, [Word(w.start + offset, w.end + offset, w.text, w.prob) for w in s.words])
        for s in segs
    ]


def segments_to_json(segs: list[Segment]) -> str:
    return json.dumps([asdict(s) for s in segs], ensure_ascii=False, separators=(",", ":"))


def segments_from_json(s: Optional[str]) -> list[Segment]:
    if not s:
        return []
    return [Segment(d["start"], d["end"], d["text"], [Word(**w) for w in d.get("words", [])]) for d in json.loads(s)]


def words_in_range(segs: list[Segment], start: float, end: float) -> list[Word]:
    """Words whose midpoint lies inside [start, end]."""
    out = []
    for s in segs:
        if s.end < start or s.start > end:
            continue
        for w in s.words:
            mid = (w.start + w.end) / 2
            if start <= mid <= end:
                out.append(w)
    return out


def text_in_range(segs: list[Segment], start: float, end: float) -> str:
    return " ".join(w.text for w in words_in_range(segs, start, end)).strip()


def slice_segments(segs: list[Segment], start: float, end: float) -> list[Segment]:
    """Segments clipped to [start, end] (times unchanged)."""
    out = []
    for s in segs:
        if s.end < start or s.start > end:
            continue
        ws = [w for w in s.words if start <= (w.start + w.end) / 2 <= end]
        text = " ".join(w.text for w in ws) if s.words else s.text
        out.append(Segment(max(s.start, start), min(s.end, end), text.strip(), ws))
    return out
