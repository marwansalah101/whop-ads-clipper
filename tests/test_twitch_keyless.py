"""Keyless Twitch: streamlink --json live checks, yt-dlp VODs, backoff/alerts, Helix fallback, check output."""
import json
import subprocess
from concurrent.futures import Future

import httpx
import numpy as np
import pytest

from clipper.auth.validate import check_twitch
from clipper.capture.live import CaptureService
from clipper.capture.twitch import HelixClient, StreamlinkLiveChecker, has_helix_keys
from clipper.capture.vods import ChannelNotFound, list_vods, parse_helix_duration, vods_ytdlp
from clipper.config import AppConfig
from clipper.errors import AuthError, TransientError

from .test_live_capture import FakeChat, FakeRecorder, live_campaign

T0 = 1_800_000_000


def proc(stdout=b"", stderr=b"", rc=0):
    return lambda cmd, **kw: subprocess.CompletedProcess(cmd, rc, stdout, stderr)


LIVE_JSON = json.dumps({"plugin": "twitch", "metadata": {"id": "1", "author": "Abc", "category": "Just Chatting", "title": "hi"},
                        "streams": {"720p60": {}, "best": {}, "worst": {}}}).encode()
OFFLINE_JSON = json.dumps({"error": "No playable streams found on this URL: https://www.twitch.tv/abc"}).encode()


def test_streamlink_checker_classifies():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, LIVE_JSON, b"")

    info = StreamlinkLiveChecker(runner=run).check("abc")
    assert info["title"] == "hi" and info["category"] == "Just Chatting" and "best" in info["streams"]
    assert calls[0][1:2] == ["--json"] and calls[0][-1] == "https://www.twitch.tv/abc"
    assert StreamlinkLiveChecker(runner=proc(OFFLINE_JSON, rc=1)).check("abc") is None
    for bad in (proc(json.dumps({"error": "Unable to open URL: https://gql.twitch.tv/gql (429 Too Many Requests)"}).encode(), rc=1),
                proc(b"garbage", b"Traceback ...", rc=1)):
        with pytest.raises(TransientError):
            StreamlinkLiveChecker(runner=bad).check("abc")

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 45)

    with pytest.raises(TransientError, match="timed out"):
        StreamlinkLiveChecker(runner=timeout).check("abc")


def test_has_helix_keys():
    assert not has_helix_keys({})
    assert not has_helix_keys({"TWITCH_CLIENT_ID": "x", "TWITCH_CLIENT_SECRET": " "})
    assert has_helix_keys({"TWITCH_CLIENT_ID": "x", "TWITCH_CLIENT_SECRET": "y"})


class SyncExecutor:
    def submit(self, fn, *a):
        f = Future()
        try:
            f.set_result(fn(*a))
        except Exception as e:
            f.set_exception(e)
        return f

    def shutdown(self, **kw):
        pass


class ScriptedChecker:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def check(self, login):
        self.calls.append(login)
        r = self.script.pop(0) if self.script else None
        if isinstance(r, Exception):
            raise r
        return r


def make(tmp_cfg, db, checker, helix=None, rec=None):
    cfgm = tmp_cfg([live_campaign()])
    rec = rec or FakeRecorder()
    svc = CaptureService(cfgm, db, helix, recorder_factory=lambda l, d: rec, chat_factory=lambda l: FakeChat(),
                         rms_fn=lambda p, hop_s=1.0: np.zeros(0), keyless_checker=checker, executor=SyncExecutor())
    return svc, rec


def test_keyless_live_detection_every_90s_and_offline_grace(tmp_cfg, db):
    checker = ScriptedChecker([None, {"title": "go"}])
    svc, rec = make(tmp_cfg, db, checker)
    assert svc.mode == "keyless"
    svc.tick(T0)            # submits check #1 (offline)
    svc.tick(T0 + 1)        # collects result
    assert checker.calls == ["abc"] and not svc.monitors["abc"].live
    svc.tick(T0 + 60)
    assert len(checker.calls) == 1  # not before 90 s
    svc.tick(T0 + 92)       # check #2: live
    svc.tick(T0 + 93)
    assert svc.monitors["abc"].live and rec.starts == 1
    assert db.kv_get("live:abc")["title"] == "go"
    # while the recorder keeps producing segments, no extra streamlink process
    db.heartbeat("segments:abc")
    n = len(checker.calls)
    for s in (200, 300, 400):
        db.execute("UPDATE heartbeats SET ts = ? WHERE component = 'segments:abc'", (T0 + s - 5,))
        svc.tick(T0 + s)
    assert len(checker.calls) == n


def test_recorder_death_triggers_immediate_recheck(tmp_cfg, db):
    checker = ScriptedChecker([{"title": "x"}, None, None])
    svc, rec = make(tmp_cfg, db, checker)
    svc.tick(T0)
    svc.tick(T0 + 1)
    assert svc.monitors["abc"].live
    rec.up = False          # streamlink exited: ended or glitch?
    svc.tick(T0 + 5)        # immediate re-check (not waiting 90 s)
    svc.tick(T0 + 6)
    assert checker.calls == ["abc", "abc"]
    svc.tick(T0 + 100)
    svc.tick(T0 + 101)      # second offline result -> grace exhausted
    assert not svc.monitors["abc"].live and db.kv_get("live:abc")["live"] is False


def test_keyless_backoff_to_5min_and_alert_after_30(tmp_cfg, db):
    err = TransientError("streamlink abc: Unable to open URL (429)")
    checker = ScriptedChecker([err] * 50)
    svc, _ = make(tmp_cfg, db, checker)
    t = T0
    delays = []
    last_call = None
    for _ in range(4000):
        before = len(checker.calls)
        svc.tick(t)
        if len(checker.calls) > before:
            if last_call is not None:
                delays.append(t - last_call)
            last_call = t
        if t - T0 > 45 * 60:
            break
        t += 5
    assert delays[:3] == [95, 185, 305]  # 90 -> 180 -> 300 (+ one tick to collect), capped at 300
    assert max(delays) <= 305
    alerts = [r["text"] for r in db.all("SELECT text FROM notifications WHERE kind='alert'")]
    assert len(alerts) == 1 and "failed for" in alerts[0] and "streamlink" in alerts[0]


def test_helix_auth_failure_falls_back_to_keyless(tmp_cfg, db):
    class BadHelix:
        def live_streams(self, logins):
            raise AuthError("twitch", "invalid client")

    checker = ScriptedChecker([{"title": "live"}])
    svc, rec = make(tmp_cfg, db, checker, helix=BadHelix())
    svc.tick(T0)
    svc.tick(T0 + 1)
    assert svc.mode == "keyless" and svc.monitors["abc"].live and checker.calls == ["abc"]
    assert "keyless mode" in db.one("SELECT text FROM notifications WHERE kind='alert'")["text"]


def test_from_env_without_keys_does_not_exit(tmp_cfg, db, monkeypatch):
    monkeypatch.delenv("TWITCH_CLIENT_ID", raising=False)
    monkeypatch.delenv("TWITCH_CLIENT_SECRET", raising=False)
    svc = CaptureService.from_env(tmp_cfg([live_campaign()]), db)
    assert svc.helix is None and svc.mode == "keyless"
    svc.executor.shutdown(wait=False)


YTDLP_JSON = json.dumps({"_type": "playlist", "id": "abc", "entries": [
    {"_type": "url_transparent", "id": "v111", "url": "https://www.twitch.tv/videos/111", "title": "Stream 1",
     "duration": 7200.0, "view_count": 50},
    {"_type": "url_transparent", "id": "v110", "url": "https://www.twitch.tv/videos/110", "title": "Stream 0", "duration": None}]}).encode()


def test_vods_via_ytdlp_and_missing_channel():
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, YTDLP_JSON, b"")

    vods = vods_ytdlp("abc", limit=5, runner=run)
    assert [v.id for v in vods] == ["v111", "v110"] and vods[0].duration_s == 7200.0
    assert "--flat-playlist" in seen[0] and seen[0][-1] == "https://www.twitch.tv/abc/videos?filter=archives&sort=time"
    with pytest.raises(ChannelNotFound):
        vods_ytdlp("nope", runner=proc(b"", b'ERROR: [twitch:videos] nope: Channel "nope" not found', rc=1))
    with pytest.raises(TransientError):
        vods_ytdlp("abc", runner=proc(b"", b"ERROR: HTTP Error 503", rc=1))


def test_vods_via_helix():
    def h(req):
        if req.url.host == "id.twitch.tv":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 5000})
        if req.url.path.endswith("/users"):
            return httpx.Response(200, json={"data": [{"id": "42", "login": "abc"}]})
        if req.url.path.endswith("/videos"):
            assert req.url.params["user_id"] == "42" and req.url.params["type"] == "archive"
            return httpx.Response(200, json={"data": [{"id": "9", "url": "https://www.twitch.tv/videos/9", "title": "t",
                                                       "duration": "1h2m3s", "view_count": 7}]})
        return httpx.Response(404)

    helix = HelixClient("cid", "sec", http=httpx.Client(transport=httpx.MockTransport(h)))
    vods = list_vods("abc", helix=helix)
    assert vods[0].id == "v9" and vods[0].duration_s == 3723
    assert parse_helix_duration("45s") == 45 and parse_helix_duration("") is None


def test_check_shows_keyless_mode(monkeypatch):
    monkeypatch.delenv("TWITCH_CLIENT_ID", raising=False)
    monkeypatch.delenv("TWITCH_CLIENT_SECRET", raising=False)
    cfg = AppConfig.model_validate({"campaigns": [live_campaign()]})
    res = check_twitch(cfg, vods_fn=lambda login: [])
    tw = next(r for r in res if r.name == "twitch")
    assert tw.ok and tw.detail.startswith("keyless mode") and "streamlink --json every 90s" in tw.detail
    assert {"streamlink", "ffmpeg", "yt-dlp"} <= {r.name for r in res}

    def missing(login):
        raise ChannelNotFound(f"twitch channel {login!r} does not exist")

    ch = next(r for r in check_twitch(cfg, vods_fn=missing) if r.name == "ch:abc")
    assert not ch.ok and "does not exist" in ch.detail
