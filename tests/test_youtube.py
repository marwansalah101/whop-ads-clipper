import json

import httplib2
import pytest
from googleapiclient.errors import HttpError

from clipper.auth.tokens import save_token
from clipper.auth.youtube import YouTubeAuth
from clipper.config import YouTubeCfg
from clipper.errors import AuthError, PublishError, TransientError
from clipper.post.base import PostContext, youtube_title
from clipper.post.youtube import YouTubePublisher


def http_error(status, reason):
    return HttpError(httplib2.Response({"status": status}),
                     json.dumps({"error": {"errors": [{"reason": reason}]}}).encode())


class FakeRequest:
    def __init__(self, script):
        self.script = list(script)

    def next_chunk(self):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeVideos:
    def __init__(self, script, stats=None):
        self.script = script
        self.bodies = []
        self.stats = stats or {}

    def insert(self, part, body, media_body):
        self.bodies.append(body)
        return FakeRequest(self.script)

    def list(self, part, id, maxResults):
        items = [{"id": i, "statistics": {"viewCount": str(v)}} for i, v in self.stats.items() if i in id.split(",")]
        return type("R", (), {"execute": lambda self_: {"items": items}})()


class FakeService:
    def __init__(self, videos):
        self._videos = videos

    def videos(self):
        return self._videos


class FakeAuth:
    def credentials(self):
        return object()


def pub(script, stats=None):
    vids = FakeVideos(script, stats)
    p = YouTubePublisher(FakeAuth(), YouTubeCfg(privacy="unlisted", audited=True), service_factory=lambda n, v, c: FakeService(vids),
                         sleep=lambda s: None)
    p._media = lambda path: object()
    return p, vids


CTX = PostContext(1, 1, "/x.mp4", "Nobody saw this coming", "Caption here.", ["#Tag", "#fyp"], "c", "https://whop.com/c")


def test_title_has_shorts_and_limit():
    assert youtube_title("Nobody saw this coming") == "Nobody saw this coming #Shorts"
    assert len(youtube_title("x" * 300)) == 100


def test_resumable_upload_with_retries():
    p, vids = pub([(None, None), http_error(503, "backendError"), ConnectionError("reset"), (None, {"id": "abc123"})])
    res = p.publish(CTX)
    assert res.external_id == "abc123" and res.url == "https://youtube.com/shorts/abc123"
    body = vids.bodies[0]
    assert body["status"]["privacyStatus"] == "unlisted"
    assert body["snippet"]["title"].endswith("#Shorts")
    assert "#Tag" in body["snippet"]["description"] and body["snippet"]["tags"] == ["Tag", "fyp"]


@pytest.mark.parametrize("err,exc", [
    (http_error(403, "quotaExceeded"), TransientError),
    (http_error(401, "authError"), AuthError),
    (http_error(400, "invalidTitle"), PublishError),
])
def test_upload_error_classification(err, exc):
    p, _ = pub([err])
    with pytest.raises(exc):
        p.publish(CTX)


def test_stats():
    p, _ = pub([], stats={"a": 1500, "b": 20})
    assert p.stats(["a", "b"]) == {"a": {"views": 1500, "likes": 0, "comments": 0}, "b": {"views": 20, "likes": 0, "comments": 0}}


def test_auth_missing_and_refresh_failure(tmp_path, monkeypatch):
    a = YouTubeAuth(tmp_path)
    with pytest.raises(AuthError):
        a.credentials()
    save_token(tmp_path, "youtube", {"token": "t", "refresh_token": "r", "client_id": "id", "client_secret": "s",
                                     "token_uri": "https://oauth2.googleapis.com/token", "expiry": "2000-01-01T00:00:00Z"})
    assert (tmp_path / "youtube.json").stat().st_mode & 0o777 == 0o600
    from google.auth.exceptions import RefreshError
    from google.oauth2.credentials import Credentials

    def boom(self, request):
        raise RefreshError("invalid_grant")

    monkeypatch.setattr(Credentials, "refresh", boom)
    with pytest.raises(AuthError) as e:
        YouTubeAuth(tmp_path).credentials()
    assert "invalid_grant" in str(e.value)
