"""End-to-end file mode: local footage -> variants -> heuristic select -> gate -> render -> queued posts."""
import pytest

from clipper.worker import Worker

from .conftest import FakeTranscriber, file_campaign


@pytest.mark.slow
def test_file_mode_end_to_end(tmp_cfg, db, video60, tmp_path):
    cfgm = tmp_cfg([file_campaign(video60, max_variants=3, max_clips_per_day=2, layout="split", require_approval=False,
                                  edit_styles=["standard", "punch_in"])])
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [10.0, 20.0, 30.0])
    for _ in range(40):
        if not w.tick():
            break
    src = db.one("SELECT * FROM sources")
    assert src["status"] == "analyzed" and src["duration"] == pytest.approx(60, abs=0.5)
    cands = db.all("SELECT * FROM candidates")
    assert len(cands) == 3
    clips = db.all("SELECT * FROM clips")
    assert len(clips) == 2  # max_clips_per_day
    rendered = [c for c in clips if c["status"] == "rendered"]
    assert rendered, [dict(c) for c in clips]
    for c in rendered:
        assert c["render_path"].endswith(".mp4")
    posts = db.all("SELECT platform FROM posts")
    assert sorted({p["platform"] for p in posts}) == ["instagram", "tiktok", "youtube"]
    # source is downloaded/analysed exactly once
    assert w.transcriber.calls == 1
    # restart safety: a new worker does not redo anything
    w2 = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [])
    w2.tick()
    assert w2.transcriber.calls == 0
