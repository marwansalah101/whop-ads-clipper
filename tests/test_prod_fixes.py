"""Phase 1 production fixes: stale sources, local in place, downloads, graceful stop, partials, heartbeats, tool paths."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from clipper import heavy, proc
from clipper.capture.file_source import (DiskSpaceError, YTDLP_FORMAT, check_disk, clean_partials, fetch_source,
                                         ytdlp_args, ytdlp_estimate)
from clipper.config import AppConfig
from clipper.ops import check_services, heavy_lock_busy
from clipper.progress import Progress, describe
from clipper.worker import Worker

from .conftest import FakeTranscriber, file_campaign, make_video


@pytest.fixture(autouse=True)
def _reset_shutdown():
    proc.reset_shutdown()
    yield
    proc.reset_shutdown()


def test_stale_sources_removed_and_reactivated(tmp_cfg, db, tmp_path, media_dir):
    v = make_video(media_dir / "keep.mp4", duration=12)
    cfgm = tmp_cfg([file_campaign(v, name="a"), {**file_campaign(v, name="old"), "source": {"url": "https://www.twitch.tv/videos/123"}}])
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [])
    w.sync()
    old = db.one("SELECT * FROM sources WHERE uri LIKE 'https://www.twitch.tv%'")
    assert old["status"] == "pending"
    # the Twitch campaign is deleted from config
    import yaml
    data = yaml.safe_load(cfgm.path.read_text())
    data["campaigns"] = [c for c in data["campaigns"] if c["name"] != "old"]
    cfgm.path.write_text(yaml.safe_dump(data))
    os.utime(cfgm.path, (time.time() + 5, time.time() + 5))
    cfgm.reload_if_changed()
    w.sync()
    assert db.one("SELECT status FROM sources WHERE id=?", (old["id"],))["status"] == "removed"
    for _ in range(6):  # never downloaded again
        w.step_download(time.time())
    assert db.one("SELECT status FROM sources WHERE id=?", (old["id"],))["status"] == "removed"


def test_local_source_processed_in_place(tmp_cfg, db, media_dir):
    v = make_video(media_dir / "inplace.mp4", duration=12)
    cfgm = tmp_cfg([file_campaign(v)])
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [])
    w.sync()
    w.step_download(time.time())
    src = db.one("SELECT * FROM sources")
    assert src["status"] == "ready" and src["local_path"] == str(v.resolve())
    assert not (cfgm.get().data_dir / "sources").exists() or not any((cfgm.get().data_dir / "sources").rglob("*.mp4"))


def test_ytdlp_format_sections_and_estimate():
    args = ytdlp_args("https://x/v", 600)
    assert YTDLP_FORMAT == "bv*[height<=1080]+ba/b[height<=1080]" and "--continue" in args
    assert args[args.index("--download-sections") + 1] == "*0-600"
    assert "--download-sections" not in ytdlp_args("https://x/v")
    meta = {"duration": 3600, "requested_formats": [{"filesize": 2_000_000_000}, {"filesize_approx": 100_000_000}]}
    run = lambda cmd: subprocess.CompletedProcess(cmd, 0, json.dumps(meta).encode(), b"")
    assert ytdlp_estimate("u", runner=run) == 2_100_000_000
    assert ytdlp_estimate("u", 600, runner=run) == pytest.approx(350_000_000)
    meta2 = {"duration": 100, "tbr": 8000}
    assert ytdlp_estimate("u", runner=lambda c: subprocess.CompletedProcess(c, 0, json.dumps(meta2).encode(), b"")) == 100_000_000


def test_disk_check_rules(tmp_path):
    gb = 1024 ** 3
    check_disk(tmp_path, 1 * gb, free_fn=lambda p: 6 * gb)
    with pytest.raises(DiskSpaceError):
        check_disk(tmp_path, 1 * gb, free_fn=lambda p: 4 * gb)        # < 5 GB floor
    with pytest.raises(DiskSpaceError):
        check_disk(tmp_path, 4 * gb, free_fn=lambda p: 7 * gb)        # < 2x expected


def test_disk_error_aborts_and_alerts(db, tmp_path):
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path / "d")}, "campaigns": [
        {"name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x/v"}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    sid = db.insert("sources", campaign_id=ids["c"], kind="file", uri="https://x/v")

    def dl(url, stem, **kw):
        raise DiskSpaceError("not enough disk: 3.0 GB free")

    assert not fetch_source(db, cfg, dict(db.one("SELECT * FROM sources WHERE id=?", (sid,))), dl)
    assert db.one("SELECT status FROM sources WHERE id=?", (sid,))["status"] == "error"
    assert "not enough disk" in db.one("SELECT text FROM notifications WHERE kind='alert'")["text"]


def test_sigterm_stops_children_quickly():
    out = {}

    def work():
        try:
            proc.run(["sleep", "30"])
        except proc.Interrupted as e:
            out["interrupted"] = str(e)

    t = threading.Thread(target=work)
    t0 = time.monotonic()
    t.start()
    time.sleep(0.3)
    assert proc.request_shutdown(grace_s=2) == 1
    t.join(5)
    assert "interrupted" in out and time.monotonic() - t0 < 5
    with pytest.raises(proc.Interrupted):
        proc.run(["true"])  # nothing new starts after shutdown


def test_interrupted_render_is_resumable(tmp_cfg, db, video60):
    cfgm = tmp_cfg([file_campaign(video60, max_variants=1, max_clips_per_day=1)])

    def stopped(job, cfg, workdir=None, progress=None, **kw):
        raise proc.Interrupted("shutdown")

    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [], render_fn=stopped,
               story_render_fn=stopped)
    with pytest.raises(proc.Interrupted):
        for _ in range(20):
            w.tick()
    clip = db.one("SELECT * FROM clips")
    assert clip["status"] == "approved" and clip["render_attempts"] == 0


def test_stale_partials_cleaned(tmp_path, db):
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path)}, "campaigns": [
        {"name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x/v"}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    gone = db.insert("sources", campaign_id=ids["c"], kind="file", uri="https://old", status="removed")
    live = db.insert("sources", campaign_id=ids["c"], kind="file", uri="https://x/v", status="pending")
    d = tmp_path / "sources" / "c"
    d.mkdir(parents=True)
    files = {n: d / n for n in (f"src{gone}.mp4.part", f"src{gone}.f137.mp4.ytdl", f"src{gone}.mp4.part-Frag12",
                                f"src{live}.mp4.part", f"src{gone}.mp4")}
    for f in files.values():
        f.write_bytes(b"x")
    assert clean_partials(db, cfg) == 3
    assert files[f"src{live}.mp4.part"].exists() and files[f"src{gone}.mp4"].exists()


def test_heartbeat_thread_and_status(db):
    p = Progress(db, "worker", every_s=0.05).start()
    p.set("render", 42.0, "clip 7 (c)")
    time.sleep(0.2)
    p.stop()
    assert describe(db, "worker").startswith("worker: render 42% (clip 7 (c)), heartbeat 0 min ago")
    p.idle()
    p.beat()
    assert "idle" in describe(db, "worker")


def test_service_alert_only_when_stale_and_idle(db, tmp_path):
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path)}})
    now = time.time()
    db.execute("INSERT INTO heartbeats(component, ts) VALUES('worker', ?), ('poster', ?)", (now - 10 * 60, now))
    assert check_services(db, cfg, now) == []                     # 10 min: fine
    db.execute("UPDATE heartbeats SET ts = ? WHERE component = 'worker'", (now - 20 * 60,))
    heavy.configure(tmp_path)
    with heavy.heavy_job("render"):
        assert heavy_lock_busy(tmp_path) and check_services(db, cfg, now) == []   # busy: no false alarm
    assert not heavy_lock_busy(tmp_path)
    assert any("worker service has not reported" in p for p in check_services(db, cfg, now))


def test_tool_prefers_venv_bin(tmp_path, monkeypatch):
    fake_bin = tmp_path / "venv" / "bin"
    fake_bin.mkdir(parents=True)
    exe = fake_bin / "yt-dlp"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
    assert proc.tool("yt-dlp") == str(exe)
    assert proc.tool("ls") in ("/usr/bin/ls", "/bin/ls")
