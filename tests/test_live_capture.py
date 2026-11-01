import shutil
import subprocess
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from clipper.capture.buffer import SegmentBuffer, SegmentRecorder, seg_start
from clipper.capture.live import CaptureService
from clipper.config import LiveCfg
from clipper.worker import Worker

from .conftest import FakeTranscriber
from .test_spikes import T0, chat_log

SEG = 10


def seg_name(ts):
    return "seg_" + datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%d-%H%M%S") + ".ts"


@pytest.fixture(scope="session")
def ts_segments(tmp_path_factory):
    """Nine 10 s MPEG-TS segments (keyframe-aligned) from testsrc + sine, like the live segmenter makes."""
    d = tmp_path_factory.mktemp("segsrc")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=90",
                    "-f", "lavfi", "-i", "sine=frequency=500:duration=90", "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "60", "-c:a", "aac", "-shortest", "-f", "segment", "-segment_time", "10", "-segment_format", "mpegts",
                    str(d / "s%03d.ts")], check=True)
    return sorted(d.glob("s*.ts"))


def place(segs, dest: Path, start_ts: float, skip=()):
    dest.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(segs):
        if i in skip:
            continue
        shutil.copy(s, dest / seg_name(start_ts + i * SEG))


def test_seg_name_roundtrip():
    assert seg_start(seg_name(T0)) == T0


def test_buffer_extract_cleanup_and_cap(tmp_path, ts_segments):
    buf = SegmentBuffer(tmp_path, keep_s=900, max_bytes=10**9, segment_s=SEG)
    place(ts_segments, tmp_path, T0)
    out, media_start, cov = buf.extract(T0 + 15, T0 + 45, tmp_path / "w" / "win.ts", recording=True)
    assert media_start == T0 + 10 and cov == pytest.approx(1.0, abs=0.05)
    from clipper import media
    assert media.probe(out).duration == pytest.approx(40, abs=1.0)  # segments 1..4 copied whole
    # gap (ad break) => low coverage
    gap = tmp_path / "gap"
    place(ts_segments, gap, T0, skip=(2, 3))
    _, _, cov2 = SegmentBuffer(gap, 900, 10**9, SEG).extract(T0 + 15, T0 + 45, tmp_path / "w" / "g.ts", recording=True)
    assert cov2 < 0.8
    # age-based cleanup keeps the segment being written
    deleted, overflow = buf.cleanup(T0 + 2000)
    assert deleted == len(ts_segments) - 1 and not overflow
    # hard size cap
    capd = tmp_path / "cap"
    place(ts_segments, capd, T0 + 5000)
    one = ts_segments[0].stat().st_size
    b2 = SegmentBuffer(capd, 900, int(one * 3.5), SEG)
    deleted, overflow = b2.cleanup(T0 + 5000)
    assert overflow and b2.total_bytes() <= one * 3.5 + one


def test_recorder_commands_and_start():
    rec = SegmentRecorder("abc", Path("/tmp/x"), LiveCfg(streamlink_args=["--twitch-low-latency"]))
    sl, ff = rec.commands()
    assert Path(sl[0]).name == "streamlink" and sl[1] == "--stdout" and "https://www.twitch.tv/abc" in sl and sl[-1] == "720p60,720p,best"
    assert "--twitch-low-latency" in sl
    assert ff[ff.index("-segment_time") + 1] == "10" and "-strftime" in ff and ff[-1].endswith("seg_%Y%m%d-%H%M%S.ts")
    assert ff[ff.index("-c") + 1] == "copy"
    started = []

    class P:
        def __init__(self, cmd, **kw):
            started.append((cmd, kw.get("env", {}).get("TZ")))
            self.stdout = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    rec = SegmentRecorder("abc", Path("/tmp/x"), LiveCfg(), popen=P)
    rec.start()
    assert rec.running() and started[1][1] == "UTC"
    rec.stop()


class FakeRecorder:
    def __init__(self):
        self.starts = 0
        self.up = False
        self.started_at = None

    def start(self):
        self.starts += 1
        self.up = True
        self.started_at = 0

    def running(self):
        return self.up

    def stop(self):
        self.up = False


class FakeChat:
    def __init__(self):
        self.messages = deque()
        self.started = 0

    def start(self):
        self.started += 1

    def stop(self):
        pass

    def drain(self):
        out = list(self.messages)
        self.messages.clear()
        return out


class FakeHelix:
    def __init__(self):
        self.live = True

    def live_streams(self, logins):
        return {l: ({"title": "stream"} if self.live else None) for l in logins}


def live_campaign():
    return {"name": "live", "campaign_url": "https://whop.com/live", "source_mode": "live_twitch",
            "source": {"streamers": ["abc"]}, "allowed_platforms": ["youtube"],
            "rules": {"min_s": 15, "max_s": 60, "required_tags": ["#abc"]}, "facecam_crop": {"x": 0, "y": 0, "w": 0.3, "h": 0.3},
            "require_approval": False}


@pytest.mark.slow
def test_capture_spike_to_candidate_to_render(tmp_cfg, db, ts_segments, tmp_path):
    cfgm = tmp_cfg([live_campaign()])
    rec, chat, helix = FakeRecorder(), FakeChat(), FakeHelix()
    svc = CaptureService(cfgm, db, helix, recorder_factory=lambda l, d: rec, chat_factory=lambda l: chat,
                         rms_fn=lambda p, hop_s=1.0: np.full(10, 0.1, dtype=np.float32))
    msgs = deque(chat_log(820, bursts=[700]))
    buf_dir = cfgm.get().data_dir / "live" / "abc" / "buffer"
    placed = False
    created = []
    for s in range(0, 821):
        now = T0 + s
        while msgs and msgs[0] < now:
            chat.messages.append(msgs.popleft())
        if s == 740 and not placed:  # segments covering 650..740 have been written by now
            place(ts_segments, buf_dir, T0 + 650)
            placed = True
        created += svc.tick(now)
    assert rec.starts == 1 and chat.started == 1
    assert db.kv_get("live:abc")["live"] is True
    assert len(created) == 1
    cand = db.one("SELECT * FROM candidates")
    assert cand["status"] == "new" and cand["source_key"] == "twitch:abc"
    peak_epoch = cand["media_offset"] + cand["peak_t"]
    assert 700 <= peak_epoch - T0 <= 710
    assert cand["win_end"] - cand["win_start"] == pytest.approx(60, abs=1)
    assert Path(cand["media_path"]).is_file()
    # worker transcribes, selects a story (heuristic), gates, renders the live window in the headline style
    w = Worker(cfgm, db, transcriber=FakeTranscriber(words_per_s=3), scene_fn=lambda p: [])
    db.kv_set("select:last_batch_at", 0)
    for _ in range(10):
        if not w.tick(T0 + 900):
            break
    clip = db.one("SELECT * FROM clips")
    assert clip is not None and clip["status"] == "rendered", dict(clip) if clip else None
    assert db.scalar("SELECT COUNT(*) FROM posts WHERE platform='youtube'") == 1
    # stream ends: needs 2 offline polls (grace) before stopping
    helix.live = False
    svc.last_poll = 0
    svc.tick(T0 + 1000)
    assert rec.up
    svc.last_poll = 0
    svc.tick(T0 + 1100)
    assert not rec.up and db.kv_get("live:abc")["live"] is False


def test_recorder_restart_backoff(tmp_cfg, db):
    cfgm = tmp_cfg([live_campaign()])
    rec = FakeRecorder()
    svc = CaptureService(cfgm, db, FakeHelix(), recorder_factory=lambda l, d: rec, chat_factory=lambda l: FakeChat(),
                         rms_fn=lambda p, hop_s=1.0: np.zeros(0))
    svc.tick(T0)
    assert rec.starts == 1
    rec.up = False  # streamlink died
    rec.started_at = T0
    svc.tick(T0 + 1)
    assert rec.starts == 1  # still inside the first backoff window (10 s)
    svc.tick(T0 + 12)
    assert rec.starts == 2
    rec.up = False
    svc.tick(T0 + 20)
    assert rec.starts == 2  # backoff doubled
    svc.tick(T0 + 45)
    assert rec.starts == 3
