"""Low-memory guarantees: heavy-job lock, per-job whisper process, chunking, streaming RMS, bench, unit limits."""
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from clipper import heavy, media
from clipper.config import AppConfig, LiveCfg, RenderCfg, TranscribeCfg
from clipper.render import RenderJob, render
from clipper.transcribe import SubprocessWhisperTranscriber, WhisperTranscriber, make_transcriber, transcribe_media

from .conftest import FakeTranscriber, make_video

ROOT = Path(__file__).resolve().parent.parent


def test_heavy_lock_reentrant_and_exclusive_across_threads(tmp_path):
    heavy.configure(tmp_path)
    order = []
    with heavy.heavy_job("outer"):
        with heavy.heavy_job("inner"):  # re-entrant in the same thread
            assert heavy.current_job() == "outer"

    def other():
        with heavy.heavy_job("other"):
            order.append("other")

    with heavy.heavy_job("first"):
        t = threading.Thread(target=other)
        t.start()
        time.sleep(0.3)
        order.append("first-done")
    t.join(5)
    assert order == ["first-done", "other"]


def test_heavy_lock_exclusive_across_processes(tmp_path):
    heavy.configure(tmp_path)
    code = ("import sys,time; sys.path.insert(0, %r); from clipper import heavy; heavy.configure(%r);\n"
            "with heavy.heavy_job('child'):\n print('locked', flush=True); time.sleep(1.5)") % (str(ROOT), str(tmp_path))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    t0 = time.monotonic()
    with heavy.heavy_job("parent"):
        waited = time.monotonic() - t0
    p.wait(10)
    assert waited > 0.8  # had to wait for the child's render/whisper to finish


def test_render_and_transcribe_hold_the_lock(tmp_path, monkeypatch, media_dir):
    heavy.configure(tmp_path)
    seen = []
    real_run = media.run

    def spy(cmd, *a, **kw):
        if "libx264" in cmd:
            seen.append(("render", heavy.current_job()))
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(media, "run", spy)
    src = make_video(media_dir / "lock.mp4", duration=6)
    render(RenderJob(str(src), 0, 3, str(tmp_path / "o.mp4")), RenderCfg(preset="ultrafast", crf=35))

    class Spy(FakeTranscriber):
        def transcribe(self, wav):
            seen.append(("transcribe", heavy.current_job()))
            return super().transcribe(wav)

    transcribe_media(Spy(), src)
    assert seen == [("render", "render"), ("transcribe", "transcribe")]


def test_subprocess_whisper_job_with_chunking(tmp_path, media_dir):
    src = make_video(media_dir / "long150.mp4", duration=150, size="160x90")
    tr = SubprocessWhisperTranscriber(TranscribeCfg(), engine="fake")
    segs = transcribe_media(tr, src, workdir=str(tmp_path), chunk_s=60)
    starts = [s.start for s in segs]
    # 3 chunks of 50 s, each re-based to its media offset
    assert min(starts) == 0 and any(49 <= s < 51 for s in starts) and any(99 <= s < 101 for s in starts)
    assert max(s.end for s in segs) <= 150.5
    assert tr.last_peak_mb and tr.last_peak_mb > 10  # the job process reported its own peak


def test_subprocess_whisper_failure_is_reported(tmp_path):
    wav = tmp_path / "missing.wav"
    tr = SubprocessWhisperTranscriber(TranscribeCfg(), engine="fake")
    with pytest.raises(RuntimeError, match="whisper job failed"):
        tr.transcribe(wav)


def test_make_transcriber_defaults_to_subprocess():
    assert isinstance(make_transcriber(TranscribeCfg()), SubprocessWhisperTranscriber)
    t = make_transcriber(TranscribeCfg(isolation="inprocess"))
    assert isinstance(t, WhisperTranscriber) and t.release_after_job
    assert TranscribeCfg().model == "base.en" and TranscribeCfg().compute_type == "int8"


def test_inprocess_release_after_job(monkeypatch):
    t = WhisperTranscriber(TranscribeCfg(), release_after_job=True)
    loads = []

    class Model:
        def transcribe(self, *a, **k):
            return iter([]), None

    def fake_load():
        if t._model is None:
            loads.append(1)
            t._model = Model()
        return t._model

    monkeypatch.setattr(t, "_load", fake_load)
    t.transcribe("/x.wav")
    assert t._model is None  # released after the job
    t.transcribe("/x.wav")
    assert len(loads) == 2  # loaded again per job


def test_streaming_rms_matches_in_memory(media_dir):
    src = make_video(media_dir / "rms.mp4", duration=12, loud_at=5)
    streamed = media.rms_series(src, hop_s=0.5)
    pcm = media.pcm_mono(src)
    hop = 4000
    n = len(pcm) // hop
    ref = np.sqrt(np.mean(pcm[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    assert len(streamed) == n
    assert np.allclose(streamed, ref, atol=1e-4)
    assert streamed[11] > 3 * streamed[2]  # loud burst at 5-8 s


def test_render_threads_on_decoder_and_encoder():
    from clipper.render import build_command

    cmd, _ = build_command(RenderJob("/in.mp4", 0, 5, "/o.mp4"), RenderCfg(), "/s.ass")
    i = cmd.index("-i")
    assert cmd[cmd.index("-threads"): cmd.index("-threads") + 2] == ["-threads", "2"] and cmd.index("-threads") < i
    assert cmd.count("-threads") == 2 and cmd[cmd.index("-filter_complex_threads") + 1] == "2"


def test_streamlink_ringbuffer_capped():
    from clipper.capture.buffer import SegmentRecorder

    sl, _ = SegmentRecorder("abc", Path("/tmp"), LiveCfg()).commands()
    assert sl[sl.index("--ringbuffer-size") + 1] == "8M" and sl[sl.index("--stream-segment-threads") + 1] == "1"


def test_systemd_memory_limits():
    want = {"worker": "1400M", "capture": "300M", "poster": "200M", "bot": "200M"}
    for svc, mx in want.items():
        unit = (ROOT / "systemd" / f"clipper-{svc}.service").read_text()
        assert re.search(rf"^MemoryMax={mx}$", unit, re.M), svc
        assert re.search(r"^Restart=always$", unit, re.M), svc
        high = re.search(r"^MemoryHigh=(\d+)M$", unit, re.M)
        assert high and int(high.group(1)) < int(mx[:-1])


@pytest.mark.slow
def test_bench_reports_peaks_and_warns(tmp_path, capsys):
    from clipper.bench import run_bench

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"paths: {{data_dir: {tmp_path / 'data'}}}\nrender: {{preset: ultrafast, crf: 35}}\n")
    lines = []
    res = run_bench(str(cfg), seconds=6, render_seconds=4, engine="fake", limit_mb=1400, printer=lines.append)
    assert set(res["stages"]) == {"idle", "scenes", "whisper", "render"}
    for st in res["stages"].values():
        assert st["ok"] and st["peak_mb"] > 0
    assert res["stages"]["render"]["child_mb"] > 20  # ffmpeg measured
    assert not res["over_limit"] and any("OK: worst stage" in l for l in lines)
    res2 = run_bench(str(cfg), seconds=4, render_seconds=3, engine="fake", skip_whisper=True, limit_mb=40, printer=lines.append)
    assert "whisper" not in res2["stages"] and "render" in res2["over_limit"]
    assert any(l.startswith("WARNING: render peaked") for l in lines)
