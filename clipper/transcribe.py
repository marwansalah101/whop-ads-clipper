"""faster-whisper transcription (base.en, int8, word timestamps, one job at a time)."""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from . import media
from .config import TranscribeCfg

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


class WhisperTranscriber:
    """Lazily loads the model on first use so services that never transcribe stay light."""

    def __init__(self, cfg: TranscribeCfg, download_root: Optional[str] = None):
        self.cfg = cfg
        self.download_root = download_root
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

    def transcribe(self, wav_path: str | Path) -> list[Segment]:
        with _JOB_LOCK:
            model = self._load()
            segments, _info = model.transcribe(
                str(wav_path),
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


def transcribe_media(transcriber: Transcriber, media_path: str | Path, start: float = 0.0,
                     dur: Optional[float] = None, workdir: Optional[str | Path] = None) -> list[Segment]:
    """Transcribe ``[start, start+dur]`` of a media file; times are media-relative."""
    with tempfile.TemporaryDirectory(dir=workdir) as td:
        wav = Path(td) / "audio.wav"
        media.extract_wav(media_path, wav, start=start or None, dur=dur)
        segs = transcriber.transcribe(wav)
    if start:
        segs = shift_segments(segs, start)
    return segs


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
