import io
import subprocess

import httpx
import pytest

from clipper.config import ServeCfg
from clipper.errors import TransientError
from clipper.post.fileserver import FileServer, Tunnel


@pytest.fixture
def server(tmp_path):
    fs = FileServer("127.0.0.1", 0, tmp_path / "serve").start()
    yield fs
    fs.stop()


def test_serves_only_registered_tokens(server, tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(bytes(range(256)) * 40)
    path = server.register(src)
    assert len(path) > 40 and path.startswith("/v/")
    base = f"http://127.0.0.1:{server.port}"
    r = httpx.get(base + path)
    assert r.status_code == 200 and r.content == src.read_bytes() and r.headers["content-type"] == "video/mp4"
    r = httpx.get(base + path, headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == src.read_bytes()[10:20]
    assert r.headers["content-range"] == f"bytes 10-19/{10240}"
    assert httpx.head(base + path).headers["content-length"] == "10240"
    assert httpx.get(base + "/v/" + "A" * 43 + ".mp4").status_code == 404
    assert httpx.get(base + "/").status_code == 404
    assert httpx.get(base + "/../clip.mp4").status_code == 404
    assert httpx.get(base + "/healthz").text == "ok"
    served = list((tmp_path / "serve").glob("*.mp4"))
    assert len(served) == 1
    server.unregister(path)
    assert httpx.get(base + path).status_code == 404
    assert not list((tmp_path / "serve").glob("*.mp4"))
    assert src.exists()  # original render kept


def test_tunnel_named_and_quick():
    assert Tunnel(ServeCfg(public_base_url="https://clips.example.com/"), lambda: 1).public_url() == "https://clips.example.com"

    class FakeProc:
        def __init__(self, *a, **kw):
            self.cmd = a[0]
            self.stderr = io.StringIO("INF starting\nINF |  https://brave-fox-1.trycloudflare.com  |\n")

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    procs = []

    def popen(*a, **kw):
        procs.append(FakeProc(*a, **kw))
        return procs[-1]

    t = Tunnel(ServeCfg(), lambda: 8787, popen=popen)
    assert t.public_url(wait_s=5) == "https://brave-fox-1.trycloudflare.com"
    assert "http://127.0.0.1:8787" in procs[0].cmd
    assert t.public_url() == "https://brave-fox-1.trycloudflare.com" and len(procs) == 1


def test_quick_tunnel_failure():
    class Dead:
        stderr = io.StringIO("ERR failed\n")

        def poll(self):
            return 1

    with pytest.raises(TransientError):
        Tunnel(ServeCfg(), lambda: 1, popen=lambda *a, **k: Dead()).public_url(wait_s=1)
