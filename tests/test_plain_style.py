"""Plain headline style (new default), plain voice, --new-headline copy regeneration, dead-ending trim."""
import json
import logging

import numpy as np
import pytest
from PIL import Image

from clipper import approval, media
from clipper.config import AppConfig, HeadlineCfg, RenderCfg
from clipper.db import dumps
from clipper.headline import headline_fit, headline_problems, render_headline_cfg, wrap_by_width
from clipper.select.base import LLMProvider
from clipper.select.runner import trim_dead_ending
from clipper.story import StorySegment, total_length
from clipper.story_render import StoryRenderJob, build_command, layout, render_story
from clipper.transcribe import Word

GOOD = ["She definitely didnt expect her friend to say THAT 😂", "Would you say that's fair? 😂",
        "This is exactly why the WHOLE internet loves her 😂🙏"]


def _alpha(path):
    return np.array(Image.open(path).convert("RGBA"))


# ------------------------------------------------------------------------------ layout + rendering
def test_plain_defaults_and_box_keeps_its_look():
    h = HeadlineCfg().effective()
    assert (h.style, h.background, h.font_px, h.weight, h.line_height) == ("plain", "black", 54, 600, 1.15)
    b = HeadlineCfg(style="box").effective()
    assert (b.background, b.font_px, b.pad_x, b.radius, b.overlap_px) == ("blur", 66, 24, 20, 12)


def test_lacy_headline_breaks_into_two_balanced_lines(tmp_path):
    img = render_headline_cfg("Lacy lost it when Speed showed up as Luffy 😭", tmp_path / "h.png", HeadlineCfg())
    assert len(img.lines) == 2 and img.lines[-1].endswith("😭") and img.lines[-1] != "😭"
    a = _alpha(img.path)
    ink = a[:, :, 3] > 127
    cols = np.flatnonzero(ink.any(axis=0))
    assert 38 <= cols[0] <= 46                                  # left-aligned at the 40 px margin
    assert ink.mean() < 0.15                                    # no box: only glyphs are opaque
    text_px = a[ink & (a[:, :, :3].min(axis=2) > 200)]          # white glyphs
    assert len(text_px) > 2000


def test_short_single_line_is_centred(tmp_path):
    img = render_headline_cfg("He really said that 😂", tmp_path / "h.png", HeadlineCfg())
    assert len(img.lines) == 1
    cols = np.flatnonzero((_alpha(img.path)[:, :, 3] > 127).any(axis=0))
    assert abs((cols[0] + cols[-1]) / 2 - 540) <= 6


def test_first_line_never_under_40_percent_of_longest():
    measure = lambda t: 10.0 * len(t)
    lines = wrap_by_width("Oh he really did that in front of absolutely everyone there", measure, 400, 3)
    widths = [measure(x) for x in lines]
    assert widths[0] >= 0.4 * max(widths) and max(widths) <= 400
    assert wrap_by_width("Short one", measure, 400, 3) == ["Short one"]


def test_plain_voice_examples_and_fit_rule():
    fit = headline_fit(HeadlineCfg())
    for g in GOOD:
        assert headline_problems(g, [], "", 40, 3, fit=fit) == [], g
    too_long = lambda text: 4
    assert any("write it shorter" in p for p in
               headline_problems("He kept going on and on about it forever 😭", [], "", 40, 3, fit=too_long))
    assert any("name" in p for p in headline_problems("Would Kai say that's fair? 😂", [], "", 40, 3, fit=fit))


def test_plain_layout_text_sits_24px_above_video():
    job = StoryRenderJob("x", [StorySegment(0, 5)], "h", "o", src_w=1920, src_h=1080)
    L = layout(job, RenderCfg(), block_bottom=150)
    assert L["headline_y"] + 150 + 24 == pytest.approx(L["fg_top"], abs=1)


def test_black_background_skips_blur_and_plain_blur_is_darker():
    job = StoryRenderJob("m.mp4", [StorySegment(0, 5), StorySegment(6, 12)], "h", "o.mp4", src_w=1920, src_h=1080)
    cmd, _ = build_command(job, RenderCfg(), "h.png", 100)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "gblur" not in graph and "color=black" in graph
    job.headline_cfg = HeadlineCfg(background="blur")
    graph = build_command(job, RenderCfg(), "h.png", 100)[0]
    graph = graph[graph.index("-filter_complex") + 1]
    assert "gblur" in graph and "rr=0.550" in graph            # 45 % darker for white plain text


def test_plain_story_render(tmp_path, video60):
    segs = [StorySegment(2, 9, "setup"), StorySegment(12, 20, "payoff")]
    job = StoryRenderJob(str(video60), segs, "Lacy lost it when Speed showed up as Luffy 😭", str(tmp_path / "p.mp4"),
                         src_w=640, src_h=360, src_fps=25)
    info = render_story(job, RenderCfg(story_preset="ultrafast", story_crf=30))
    assert (info.width, info.height) == (1080, 1920)
    frame = tmp_path / "f.png"
    media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", "1", "-i", job.out_path, "-frames:v", "1",
               str(frame)])
    px = np.array(Image.open(frame).convert("RGB"))
    assert px[30:200, 30:300].max() < 20          # solid black canvas above the text
    assert px[1700:1900].max() < 20               # and below the video


# ------------------------------------------------------------------------------ ending
def _words(*spans):
    return [Word(a, b, "w") for a, b in spans]


def test_dead_ending_trimmed_to_last_speech_and_motion(caplog):
    segs = [StorySegment(2, 8, "setup"), StorySegment(10, 26, "payoff")]
    words = _words((10.5, 11.0), (19.5, 20.0))                 # last word ends at 20.0
    motion = lambda path, start, dur: (np.arange(start, start + dur, 0.1),
                                       np.array([8.0 if t < 20.6 else 0.2 for t in np.arange(start, start + dur, 0.1)]))
    with caplog.at_level(logging.INFO):
        out = trim_dead_ending(segs, "x.mp4", words, None, 0.0, (0, 180), 10, 60, motion_fn=motion)
    assert out[-1].end == pytest.approx(20.9, abs=0.11)        # last movement 20.6 + 0.3, inside 20.0 + 1.5
    assert "ending trimmed" in caplog.text and "motion until" in caplog.text
    # no motion data: still ends at most 1.5 s after the last word
    out = trim_dead_ending(segs, None, words, None, 0.0, (0, 180), 10, 60, motion_fn=None)
    assert out[-1].end == pytest.approx(21.5)


def test_short_story_gets_more_setup_not_dead_air():
    segs = [StorySegment(6, 9, "setup"), StorySegment(10, 22, "payoff")]  # 15 s
    out = trim_dead_ending(segs, None, _words((19.0, 19.5)), None, 0.0, (0, 180), 10, 60, motion_fn=None)
    assert out[-1].end == pytest.approx(21.0) and total_length(out) >= 15 - 1e-6
    assert out[0].start == pytest.approx(5.0)          # 1 s more setup instead of 1 s of dead air
    # window can't give more setup and the campaign minimum would break: keep the original ending
    out = trim_dead_ending(segs, None, _words((19.0, 19.5)), None, 0.0, (6, 180), 15, 60, motion_fn=None)
    assert out[-1].end == 22


# ------------------------------------------------------------------------------ --new-headline
class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def _seed_clip(db, status="rendered", post_status="queued"):
    cfg = AppConfig.model_validate({"campaigns": [{
        "name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x"}, "people": ["Lacy"],
        "rules": {"min_s": 10, "max_s": 60, "required_tags": ["#Tag"], "required_text": ["@brand"]}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    cand = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path="/x", win_start=0, win_end=60)
    segs = json.dumps([{"start": 10, "end": 18, "role": "setup", "zoom": 1, "cx": .5, "cy": .5},
                       {"start": 20, "end": 30, "role": "payoff", "zoom": 1, "cx": .5, "cy": .5}])
    clip = db.insert("clips", campaign_id=ids["c"], candidate_id=cand, source_key="file:1", media_path="/x", start=10,
                     end=30, abs_start=10, abs_end=30, edit_style="story", hook="Lacy's day becomes a whole situation 😭",
                     caption="Old. @brand", hashtags_json=dumps(["#Tag"]), selector="codex_exec", status=status,
                     segments_json=segs, transcript_text="lacy said she didnt expect that at all", owner_state="approved")
    db.insert("posts", clip_id=clip, platform="youtube", status=post_status)
    return cfg, dict(db.one("SELECT * FROM clips WHERE id = ?", (clip,)))


def test_regenerate_copy_rewrites_low_scores_without_db_writes(db):
    cfg, clip = _seed_clip(db)
    first = json.dumps({"headline": "Lacy got surprised by what happened 😭", "caption": "So unexpected", "hashtags": []})
    low = json.dumps({"ratings": [{"candidate_id": clip["id"], "headline": 5, "caption": 8, "why": "too bland"}]})
    second = json.dumps({"headline": "Lacy definitely didnt expect THAT 😭", "caption": "She was not ready", "hashtags": ["#lol"]})
    high = json.dumps({"ratings": [{"candidate_id": clip["id"], "headline": 9, "caption": 8, "why": "real"}]})
    p = FakeProvider([first, low, second, high])
    res = approval.regenerate_copy(clip, cfg.campaigns[0], cfg, [p])
    assert res["headline"] == "Lacy definitely didnt expect THAT 😭" and res["rating"]["headline"] == 9
    assert res["caption"].startswith("She was not ready") and "@brand" in res["caption"] and "#Tag" in res["hashtags"]
    assert "too bland" in p.prompts[2]
    assert db.one("SELECT hook FROM clips WHERE id = ?", (clip["id"],))["hook"] == clip["hook"]  # nothing written


def test_save_copy_rerenders_and_reapproves_but_never_touches_posted(db):
    cfg, clip = _seed_clip(db)
    res = {"headline": "Lacy definitely didnt expect THAT 😭", "caption": "She was not ready @brand",
           "hashtags": ["#Tag"], "source": "fake"}
    msg = approval.save_copy(db, clip["id"], res)
    row = db.one("SELECT * FROM clips WHERE id = ?", (clip["id"],))
    assert "re-renders" in msg and row["status"] == "approved" and row["owner_state"] == "rerender"
    assert row["hook"] == res["headline"] and row["render_attempts"] == 0
    assert db.scalar("SELECT status FROM posts WHERE clip_id = ?", (clip["id"],)) == "discarded"


def test_save_copy_refuses_posted_clip(db):
    cfg, clip = _seed_clip(db, post_status="published")
    msg = approval.save_copy(db, clip["id"], {"headline": "x", "caption": "y", "hashtags": [], "source": "f"})
    assert "already posted" in msg
    assert db.one("SELECT hook FROM clips WHERE id = ?", (clip["id"],))["hook"] == clip["hook"]
