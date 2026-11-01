"""PyAV pin + whisper smoke test in `clipper check`."""
import wave
from pathlib import Path

import numpy as np

from clipper.auth.validate import check_av_version, check_whisper
from clipper.config import AppConfig, TranscribeCfg
from clipper.transcribe import WhisperTranscriber, load_wav_16k

ROOT = Path(__file__).resolve().parent.parent


def test_requirements_pin_av():
    reqs = (ROOT / "requirements.txt").read_text().splitlines()
    assert "av>=18,<19" in reqs


def test_av_version_check():
    assert check_av_version("18.1.0").ok
    bad = check_av_version("19.0.2")
    assert not bad.ok and "need >=18,<19" in bad.detail
    assert not check_av_version("17.0.0").ok and not check_av_version(None).ok


def _wav(path, rate=16000, channels=1, n=32000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.sin(np.arange(n * channels) / 10) * 10000).astype(np.int16).tobytes())
    return path


def test_load_wav_16k_and_fallback(tmp_path):
    a = load_wav_16k(_wav(tmp_path / "ok.wav"))
    assert a.dtype == np.float32 and a.shape == (32000,) and np.abs(a).max() <= 1.0
    assert load_wav_16k(_wav(tmp_path / "44k.wav", rate=44100)) is None
    assert load_wav_16k(_wav(tmp_path / "st.wav", channels=2)) is None
    assert load_wav_16k(tmp_path / "missing.wav") is None


def test_transcriber_passes_array_not_path(tmp_path, monkeypatch):
    seen = []

    class Model:
        def transcribe(self, audio, **kw):
            seen.append(audio)
            return iter([]), None

    t = WhisperTranscriber(TranscribeCfg())
    monkeypatch.setattr(t, "_load", lambda: Model())
    t.transcribe(_wav(tmp_path / "a.wav"))
    t.transcribe(_wav(tmp_path / "b.wav", rate=22050))
    assert isinstance(seen[0], np.ndarray)            # PyAV never touched for our own wavs
    assert isinstance(seen[1], str)                   # other formats still go through faster-whisper's decoder


def test_check_whisper_smoke(tmp_path):
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path / "data")}})
    res = {r.name: r for r in check_whisper(cfg, engine="fake")}
    assert "pyav" in res
    assert res["whisper"].ok and "transcribed 2 s test tone" in res["whisper"].detail and "faster-whisper" in res["whisper"].detail


def test_check_whisper_reports_failure(tmp_path, monkeypatch):
    import clipper.transcribe as tr

    def boom(self, chunks):
        raise RuntimeError("whisper job failed (1): TypeError: open() got an unexpected keyword argument 'metadata_errors'")

    monkeypatch.setattr(tr.SubprocessWhisperTranscriber, "transcribe_chunks", boom)
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path / "data")}})
    w = next(r for r in check_whisper(cfg) if r.name == "whisper")
    assert not w.ok and "metadata_errors" in w.detail and "smoke test FAILED" in w.detail
