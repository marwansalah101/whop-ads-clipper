"""One transcription job in its own process: load model, transcribe wav(s), write JSON, exit.

Run by :class:`clipper.transcribe.SubprocessWhisperTranscriber`.  Exiting returns all model
and audio memory to the OS, which matters on a 2 GiB host.

    python -m clipper.whisper_job --out result.json --wav a.wav [--wav b.wav ...] [--offset 0 --offset 600 ...]
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import wave
from dataclasses import asdict


def _fake_transcribe(wav: str):
    """Deterministic engine for offline tests/benchmarks (no model download)."""
    from .transcribe import Segment, Word

    with wave.open(wav) as w:
        dur = w.getnframes() / float(w.getframerate())
    words = [Word(t * 0.5, t * 0.5 + 0.4, f"word{t}") for t in range(int(dur * 2))]
    segs = []
    for i in range(0, len(words), 10):
        chunk = words[i:i + 10]
        segs.append(Segment(chunk[0].start, chunk[-1].end, " ".join(w.text for w in chunk), chunk))
    return segs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m clipper.whisper_job")
    p.add_argument("--wav", action="append", required=True)
    p.add_argument("--offset", action="append", type=float, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="base.en")
    p.add_argument("--compute-type", default="int8")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--language", default="en")
    p.add_argument("--no-vad", action="store_true")
    p.add_argument("--download-root", default=None)
    p.add_argument("--engine", choices=["faster_whisper", "fake"], default="faster_whisper")
    a = p.parse_args(argv)
    offsets = a.offset or [0.0] * len(a.wav)
    if len(offsets) != len(a.wav):
        print("--offset count must match --wav count", file=sys.stderr)
        return 2
    from .config import TranscribeCfg
    from .transcribe import WhisperTranscriber, shift_segments

    if a.engine == "fake":
        run = _fake_transcribe
    else:
        tr = WhisperTranscriber(TranscribeCfg(model=a.model, compute_type=a.compute_type, device=a.device, threads=a.threads,
                                              language=a.language, vad_filter=not a.no_vad), download_root=a.download_root)
        run = tr.transcribe
    out = []
    for wav, off in zip(a.wav, offsets):
        segs = run(wav)
        out += shift_segments(segs, off) if off else segs
    with open(a.out, "w") as fh:
        json.dump({"segments": [asdict(s) for s in out],
                   "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
