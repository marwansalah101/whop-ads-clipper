"""Meta Unified-login (system-user) Instagram tokens on graph.facebook.com."""
import json
import time

import httpx
import pytest

from clipper.auth.instagram import InstagramAuth, cli_instagram, describe, discover_ig_user
from clipper.auth.tokens import load_token, save_token
from clipper.config import AppConfig, InstagramCfg, ServeCfg
from clipper.db import Database
from clipper.post.base import PostContext
from clipper.post.fileserver import FileServer, Tunnel
from clipper.post.instagram import InstagramPublisher, build_instagram, expiry_job, maintenance_jobs

TOKEN = "EAAGsystemusertoken123456"
SCOPES = ["instagram_basic", "instagram_content_publish", "instagram_manage_insights", "pages_show_list",
          "pages_read_engagement", "business_management"]


class FakeMeta:
    def __init__(self, token_type="SYSTEM_USER", expires_at=0, scopes=SCOPES, valid=True, pages=True, ig_accounts=True):
        self.token_type, self.expires_at, self.scopes, self.valid = token_type, expires_at, scopes, valid
        self.pages, self.ig_accounts = pages, ig_accounts
        self.calls = []

    def __call__(self, req: httpx.Request):
        self.calls.append((req.method, req.url.host, req.url.path))
        p = req.url.path
        if req.url.host == "tunnel.test":
            return httpx.Response(200, text="ok")
        assert req.url.host == "graph.facebook.com", req.url
        if p.endswith("/debug_token"):
            assert req.url.params["access_token"] == "123|appsecret" and req.url.params["input_token"] == TOKEN
            return httpx.Response(200, json={"data": {"app_id": "123", "type": self.token_type, "is_valid": self.valid,
                                                       "expires_at": self.expires_at, "data_access_expires_at": 0,
                                                       "scopes": self.scopes}})
        if p.endswith("/me/accounts"):
            if not self.pages:
                return httpx.Response(200, json={"data": [{"id": "55", "name": "Page w/o IG"}]})
            return httpx.Response(200, json={"data": [{"id": "55", "name": "Clips Page",
                                                       "instagram_business_account": {"id": "1784", "username": "clipsacct"}}]})
        if p.endswith("/me/instagram_accounts"):
            if not self.ig_accounts:
                return httpx.Response(400, json={"error": {"message": "Unknown path", "code": 2500}})
            return httpx.Response(200, json={"data": [{"id": "1799", "username": "viaigaccts"}]})
        if p.endswith("/me/businesses"):
            return httpx.Response(200, json={"data": []})
        if p.endswith("/1784") or p.endswith("/1799"):
            return httpx.Response(200, json={"username": "clipsacct", "id": p.rsplit("/", 1)[1]})
        if p.endswith("/content_publishing_limit"):
            return httpx.Response(200, json={"data": [{"quota_usage": 1, "config": {"quota_total": 50}}]})
        if p.endswith("/1784/media"):
            return httpx.Response(200, json={"id": "c1"})
        if p.endswith("/c1"):
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if p.endswith("/media_publish"):
            return httpx.Response(200, json={"id": "m1"})
        if p.endswith("/m1"):
            return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/x/"})
        if p.endswith("/m1/insights"):
            return httpx.Response(200, json={"data": [{"name": "views", "values": [{"value": 77}]}]})
        return httpx.Response(404, json={"error": {"message": "nope", "code": 100}})


@pytest.fixture(autouse=True)
def app_env(monkeypatch):
    monkeypatch.setenv("META_APP_ID", "123")
    monkeypatch.setenv("META_APP_SECRET", "appsecret")


def run_cli(tmp_path, fake, **kw):
    out = []
    rc = cli_instagram(tmp_path, token=TOKEN, http=httpx.Client(transport=httpx.MockTransport(fake)),
                       printer=out.append, **kw)
    return rc, "\n".join(out)


def test_cli_discovers_via_pages_and_stores_token(tmp_path):
    rc, out = run_cli(tmp_path, FakeMeta())
    assert rc == 0, out
    d = load_token(tmp_path, "instagram")
    assert d["host"] == "graph.facebook.com" and d["ig_user_id"] == "1784" and d["token_type"] == "SYSTEM_USER"
    assert d["expires_at"] == 0 and d["access_token"] == TOKEN
    assert (tmp_path / "instagram.json").stat().st_mode & 0o777 == 0o600
    assert "expires never" in out and "WARNING" not in out


def test_cli_falls_back_to_me_instagram_accounts_and_explicit_id(tmp_path):
    fake = FakeMeta(pages=False)
    rc, out = run_cli(tmp_path, fake)
    assert rc == 0 and load_token(tmp_path, "instagram")["ig_user_id"] == "1799"
    fake2 = FakeMeta()
    rc, _ = run_cli(tmp_path, fake2, ig_user_id="1784")
    assert rc == 0 and not any(p.endswith("/me/accounts") for _, _, p in fake2.calls)


def test_discovery_failure_asks_for_id(tmp_path):
    rc, out = run_cli(tmp_path, FakeMeta(pages=False, ig_accounts=False))
    assert rc == 2 and "--ig-user-id" in out


@pytest.mark.parametrize("kw,frag", [({"token_type": "PAGE"}, "not accepted"), ({"valid": False}, "not valid")])
def test_cli_rejects_bad_tokens(tmp_path, kw, frag):
    rc, out = run_cli(tmp_path, FakeMeta(**kw))
    assert rc == 2 and frag in out and not (tmp_path / "instagram.json").exists()


def test_user_token_with_missing_scope_warns(tmp_path):
    rc, out = run_cli(tmp_path, FakeMeta(token_type="USER", expires_at=time.time() + 50 * 86400,
                                         scopes=["instagram_basic", "instagram_content_publish"]))
    assert rc == 0 and "missing required scopes: instagram_manage_insights" in out


def unified_auth(tmp_path, fake, expires_at=0):
    save_token(tmp_path / "tokens", "instagram", {"access_token": TOKEN, "host": "graph.facebook.com", "ig_user_id": "1784",
                                                  "user_id": "1784", "token_type": "SYSTEM_USER", "expires_at": expires_at})
    return InstagramAuth(tmp_path / "tokens", httpx.Client(transport=httpx.MockTransport(fake)))


def test_publish_and_insights_on_graph_facebook_com(tmp_path):
    fake = FakeMeta()
    auth = unified_auth(tmp_path, fake)
    fs = FileServer("127.0.0.1", 0, tmp_path / "serve")
    pub = InstagramPublisher(auth, InstagramCfg(), fs, Tunnel(ServeCfg(public_base_url="https://tunnel.test"), lambda: fs.port),
                             sleep=lambda s: None)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    try:
        res = pub.publish(PostContext(1, 1, str(clip), "Hook", "Cap.", ["#T"], "c", "u"))
    finally:
        fs.stop()
    assert res.external_id == "m1"
    api = [(h, p) for _, h, p in fake.calls if h != "tunnel.test"]
    assert all(h == "graph.facebook.com" for h, _ in api)
    paths = [p for _, p in api]
    for want in ("/v23.0/1784/content_publishing_limit", "/v23.0/1784/media", "/v23.0/1784/media_publish"):
        assert want in paths
    assert pub.stats(["m1"]) == {"m1": {"views": 77}}
    assert pub.whoami() == "@clipsacct"


def test_legacy_file_keeps_instagram_login_host(tmp_path):
    save_token(tmp_path, "instagram", {"access_token": "IGQ123456789", "user_id": "9"})
    a = InstagramAuth(tmp_path)
    assert a.host == "graph.instagram.com" and not a.is_unified and a.base("v23.0") == "https://graph.instagram.com/v23.0"


def test_maintenance_jobs_by_expiry(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    cfg = AppConfig()
    assert maintenance_jobs(db, cfg, unified_auth(tmp_path, FakeMeta(), expires_at=0)) == []
    jobs = maintenance_jobs(db, cfg, unified_auth(tmp_path, FakeMeta(), expires_at=time.time() + 30 * 86400))
    assert [j[0] for j in jobs] == ["ig_token_expiry"]
    save_token(tmp_path / "legacy", "instagram", {"access_token": "IGQ123456789", "user_id": "9"})
    assert [j[0] for j in maintenance_jobs(db, cfg, InstagramAuth(tmp_path / "legacy"))] == ["ig_token_refresh"]


def test_expiry_job_alerts_7_days_before_then_pauses(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    now = time.time()
    auth = unified_auth(tmp_path, FakeMeta(), expires_at=now + 10 * 86400)
    expiry_job(db, AppConfig(), auth, now)
    assert db.scalar("SELECT COUNT(*) FROM notifications") == 0
    expiry_job(db, AppConfig(), auth, now + 4 * 86400)  # 6 days left
    assert "expires in 6.0 days" in db.one("SELECT text FROM notifications")["text"]
    expiry_job(db, AppConfig(), auth, now + 11 * 86400)
    assert db.platform_paused("instagram")["reason"].startswith("auth")


def test_check_describe_output(tmp_path):
    ok, detail = describe(unified_auth(tmp_path, FakeMeta()))
    assert ok and detail == "@clipsacct · token SYSTEM_USER · expires never · missing scopes: none"
    ok, detail = describe(unified_auth(tmp_path, FakeMeta(token_type="USER", expires_at=time.time() + 3 * 86400,
                                                          scopes=["instagram_basic"])))
    assert not ok and "token USER" in detail and "(SOON)" in detail
    assert "missing scopes: instagram_content_publish, instagram_manage_insights" in detail


def test_build_instagram_uses_unified_token(tmp_path):
    cfg = AppConfig.model_validate({"paths": {"tokens_dir": str(tmp_path / "tokens"), "data_dir": str(tmp_path / "data")}})
    unified_auth(tmp_path, FakeMeta())
    pub, jobs = build_instagram(cfg, Database(tmp_path / "db.sqlite"))
    assert pub.base == "https://graph.facebook.com/v23.0" and jobs == []
