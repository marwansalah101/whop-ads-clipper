from clipper.config import AppConfig
from clipper.db import dumps
from clipper.gate import gate_clip, similarity


def setup(db, mode="file", **rules):
    src = {"url": "https://x/a.mp4"} if mode == "file" else {"streamers": ["abc"]}
    cfg = AppConfig.model_validate({"campaigns": [{
        "name": "c", "campaign_url": "u", "source_mode": mode, "source": src,
        "rules": {"min_s": 10, "max_s": 30, "required_tags": ["#T"], "banned_words": ["sponsor"], **rules}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    return cfg, ids["c"]


def add_clip(db, cid, media, start=0.0, end=15.0, style="standard", text="hello there " * 10, status="selected",
             source_key="file:1", **kw):
    cand = db.insert("candidates", campaign_id=cid, source_key=source_key, media_path=str(media), win_start=0, win_end=60)
    data = dict(campaign_id=cid, candidate_id=cand, source_key=source_key, media_path=str(media), start=start, end=end,
                abs_start=start, abs_end=end, edit_style=style, hook="Big hook", caption="Caption",
                hashtags_json=dumps(["#T"]), transcript_text=text, word_count=len(text.split()), selector="t", status=status)
    data.update(kw)
    i = db.insert("clips", **data)
    return dict(db.one("SELECT * FROM clips WHERE id=?", (i,)))


def test_gate_pass_and_length(db, video60):
    cfg, cid = setup(db)
    assert gate_clip(db, cfg, add_clip(db, cid, video60), cfg.campaigns[0]).ok
    r = gate_clip(db, cfg, add_clip(db, cid, video60, start=0, end=5), cfg.campaigns[0])
    assert not r.ok and "length" in r.reason


def test_gate_banned_tags_and_words(db, video60):
    cfg, cid = setup(db)
    r = gate_clip(db, cfg, add_clip(db, cid, video60, text="this sponsor rocks " * 5), cfg.campaigns[0])
    assert "banned" in r.reason
    r = gate_clip(db, cfg, add_clip(db, cid, video60, hashtags_json=dumps(["#x"])), cfg.campaigns[0])
    assert "missing required tags" in r.reason


def test_gate_silence(db, video_silent):
    cfg, cid = setup(db)
    r = gate_clip(db, cfg, add_clip(db, cid, video_silent, 0, 15), cfg.campaigns[0])
    assert not r.ok and "silence" in r.reason


def test_gate_live_min_words(db, video60):
    cfg, cid = setup(db, mode="live_twitch")
    r = gate_clip(db, cfg, add_clip(db, cid, video60, text="too few words"), cfg.campaigns[0])
    assert "words" in r.reason


def test_dedupe_range_and_transcript(db, video60):
    cfg, cid = setup(db)
    add_clip(db, cid, video60, 0, 15, status="rendered", text="alpha beta gamma delta epsilon zeta eta theta iota kappa")
    # same style, start shift < 5s => duplicate
    r = gate_clip(db, cfg, add_clip(db, cid, video60, 3, 18, text="unrelated words entirely here now ok yes"), cfg.campaigns[0])
    assert "overlapping range" in r.reason
    # different style, same range: a repost of the same moment -> only allowed when max_reposts > 1
    variant = add_clip(db, cid, video60, 0, 15, style="punch_in", text="alpha beta gamma delta epsilon zeta eta theta iota kappa")
    r = gate_clip(db, cfg, variant, cfg.campaigns[0])
    assert not r.ok and "max_reposts 1" in r.reason
    cfg.campaigns[0].max_reposts = 2
    assert gate_clip(db, cfg, variant, cfg.campaigns[0]).ok
    cfg.campaigns[0].max_reposts = 1
    # other source with near-identical transcript => duplicate
    r = gate_clip(db, cfg, add_clip(db, cid, video60, 30, 45, source_key="file:2",
                                    text="alpha beta gamma delta epsilon zeta eta theta iota lambda"), cfg.campaigns[0])
    assert "similarity" in r.reason


def test_similarity():
    assert similarity("a b c d".split(), "a b c d".split()) == 1.0
    assert similarity([], ["a"]) == 0.0
