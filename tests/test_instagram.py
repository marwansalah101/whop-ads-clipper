import json
import time

import httpx
import pytest

from clipper.auth.instagram import InstagramAuth, cli_instagram
from clipper.auth.tokens import load_token, save_token
from clipper.config import AppConfig, InstagramCfg, ServeCfg
from clipper.db import Database
from clipper.errors import AuthError, TransientError
from clipper.post.base import PostContext
from clipper.post.fileserver import FileServer, Tunnel
from clipper.post.instagram import InstagramPublisher, refresh_job


class FakeIG:
    """Simulates graph.instagram.com + the public tunnel host."""

    def __init__(self, fs, quota=3, statuses=("IN_PROGRESS", "FINISHED"), fail_code=None):
        self.fs = fs
        self.quota = quota
        self.statuses = list(statuses)
        self.fail_code = fail_code
        self.calls = []
        self.served_during_create = None

    def __call__(self, req: httpx.Request):
        path = req.url.path
        self.calls.append((req.method, path))
        if req.url.host == "tunnel.test":
            return httpx.Response(200, text="ok")
        if self.fail_code:
            return httpx.Response(400, json={"error": {"message": "bad token", "type": "OAuthException", "code": self.fail_code}})
        if path.endswith("/content_publishing_limit"):
            return httpx.Response(200, json={"data": [{"quota_usage": self.quota, "config": {"quota_total": 50}}]})
        if path.endswith("/media") and req.method == "POST":
            form = httpx.QueryParams(req.content.decode())
            assert form["media_type"] == "REELS" and "#Tag" in form["caption"]
            url = form["video_url"]
            assert url.startswith("https://tunnel.test/v/")
            self.served_during_create = self.fs.lookup(url.replace("https://tunnel.test", ""))
            return httpx.Response(200, json={"id": "container1"})
        if path.endswith("/container1"):
            return httpx.Response(200, json={"status_code": self.statuses.pop(0), "status": "msg"})
        if path.endswith("/media_publish"):
            return httpx.Response(200, json={"id": "media9"})
        if path.endswith("/media9"):
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/abc/"})
        if path.endswith("/insights"):
            return httpx.Response(200, json={"data": [{"name": "views", "values": [{"value": 4321}]}]})
        if path.endswith("/me"):
            return httpx.Response(200, json={"user_id": "1784", "username": "clipsacct"})
        return httpx.Response(404, json={"error": {"message": "nope", "code": 100}})


def make(tmp_path, **fake_kw):
    save_token(tmp_path / "tokens", "instagram", {"access_token": "IGTOKEN123456", "user_id": "1784",
                                                  "expires_at": time.time() + 50 * 86400, "refreshed_at": time.time()})
    fs = FileServer("127.0.0.1", 0, tmp_path / "serve")
    fake = FakeIG(fs, **fake_kw)
    http = httpx.Client(transport=httpx.MockTransport(fake))
    auth = InstagramAuth(tmp_path / "tokens", http)
    pub = InstagramPublisher(auth, InstagramCfg(), fs, Tunnel(ServeCfg(public_base_url="https://tunnel.test"), lambda: fs.port),
                             http=http, sleep=lambda s: None)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x" * 100)
    ctx = PostContext(1, 1, str(clip), "Hook", "Caption.", ["#Tag"], "c", "https://whop.com/c")
    return pub, fake, ctx, fs


def test_publish_reel_flow(tmp_path):
    pub, fake, ctx, fs = make(tmp_path)
    try:
        res = pub.publish(ctx)
    finally:
        fs.stop()
    assert res.external_id == "media9" and res.url == "https://www.instagram.com/reel/abc/"
    assert fake.served_during_create is not None  # file was live while IG fetched it
    assert not list((tmp_path / "serve").glob("*.mp4"))  # deleted after publish
    paths = [p for _, p in fake.calls]
    assert paths.index("/v23.0/1784/media") < paths.index("/v23.0/1784/media_publish")
    assert pub.stats(["media9"]) == {"media9": {"views": 4321}}


def test_quota_and_container_errors(tmp_path):
    pub, _, ctx, fs = make(tmp_path, quota=50)
    with pytest.raises(TransientError):
        pub.publish(ctx)
    pub, _, ctx, fs = make(tmp_path, statuses=("IN_PROGRESS",) * 5)
    with pytest.raises(TransientError):
        pub.publish(ctx)
    fs.stop()
    assert not list((tmp_path / "serve").glob("*.mp4"))
    pub, _, ctx, fs = make(tmp_path, statuses=("ERROR",))
    with pytest.raises(TransientError):
        pub.publish(ctx)
    fs.stop()


def test_expired_token_is_auth_error(tmp_path):
    pub, _, ctx, fs = make(tmp_path, fail_code=190)
    with pytest.raises(AuthError):
        pub.publish(ctx)


def test_token_exchange_refresh_and_cli(tmp_path, monkeypatch):
    seen = []

    def h(req):
        seen.append(str(req.url.path))
        if req.url.path == "/oauth/access_token":
            return httpx.Response(200, json={"data": [{"access_token": "SHORT_TOKEN_1", "user_id": "1"}]})
        if req.url.path == "/access_token":
            assert req.url.params["grant_type"] == "ig_exchange_token"
            return httpx.Response(200, json={"access_token": "LONG_TOKEN_1", "expires_in": 5184000})
        if req.url.path == "/refresh_access_token":
            return httpx.Response(200, json={"access_token": "LONG_TOKEN_2", "expires_in": 5184000})
        if req.url.path == "/me":
            return httpx.Response(200, json={"user_id": "1784", "username": "acct"})
        return httpx.Response(404, json={})

    http = httpx.Client(transport=httpx.MockTransport(h))
    monkeypatch.setenv("IG_APP_ID", "app")
    monkeypatch.setenv("IG_APP_SECRET", "secret")
    monkeypatch.setenv("IG_REDIRECT_URI", "https://example.com/cb")
    out = []
    rc = cli_instagram(tmp_path, code="https://example.com/cb?code=AQB123#_", http=http, printer=out.append)
    assert rc == 0 and load_token(tmp_path, "instagram")["access_token"] == "LONG_TOKEN_1"
    auth = InstagramAuth(tmp_path, http)
    now = time.time()
    assert not auth.needs_refresh(now)
    assert auth.needs_refresh(now + 31 * 86400)
    auth.refresh(now + 31 * 86400)
    assert load_token(tmp_path, "instagram")["access_token"] == "LONG_TOKEN_2"


def test_refresh_job_failure_pauses(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    save_token(tmp_path, "instagram", {"access_token": "OLDTOKEN123", "user_id": "1", "expires_at": time.time() + 86400,
                                       "refreshed_at": time.time() - 40 * 86400})
    http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "Session expired", "code": 190}})))
    refresh_job(db, AppConfig(), InstagramAuth(tmp_path, http), time.time())
    assert db.platform_paused("instagram")["reason"].startswith("auth")
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 1
