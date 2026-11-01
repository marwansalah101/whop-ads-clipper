"""Round 4 phase 1: merged headline block, clip-page voice, self-check, previews."""
import json

import numpy as np
import pytest
from PIL import Image

from clipper.config import AppConfig, CaptionFormat, HeadlineCfg
from clipper.headline import headline_problems, render_headline_cfg, voice_problems
from clipper.select.base import CampaignBrief, CandidateInfo, LLMProvider, finalize_caption, finalize_tags
from clipper.select.runner import voice_check

REF2 = "Marlon got scared seeing Lacy's water bottle fly on the screen 😭🙏"


def _alpha(path):
    return np.array(Image.open(path).convert("RGBA"))[:, :, 3]


def test_ref2_headline_is_one_connected_block_without_gaps(tmp_path):
    import cv2

    img = render_headline_cfg(REF2, tmp_path / "h.png", HeadlineCfg(style="box"))
    a = _alpha(img.path) > 127
    n, labels = cv2.connectedComponents(a.astype(np.uint8))
    assert n == 2  # background + exactly one block
    rows = np.flatnonzero(a.any(axis=1))
    assert rows[-1] - rows[0] + 1 == len(rows)            # no fully transparent row inside the block
    for y in rows:                                       # and no horizontal hole in any row
        xs = np.flatnonzero(a[y])
        assert xs[-1] - xs[0] + 1 == len(xs)
    assert len(img.lines) in (2, 3) and img.font_px == 66
    assert abs((img.block_bottom - img.block_top) - (rows[-1] - rows[0] + 1)) <= 2
    # outer corners are rounded: the very first row is narrower than the row 20 px further down
    w0 = a[rows[0]].sum()
    w20 = a[rows[0] + 20].sum()
    assert w0 < w20
    # text is black on the block
    rgba = np.array(Image.open(img.path).convert("RGBA"))
    assert ((rgba[:, :, :3].sum(axis=2) < 60) & a).sum() > 5000


def test_block_is_centered_and_config_tunes_it(tmp_path):
    big = render_headline_cfg("Jason kept poking everyone with his sword 😭", tmp_path / "a.png",
                              HeadlineCfg(style="box", font_px=80, pad_x=30))
    small = render_headline_cfg("Jason kept poking everyone with his sword 😭", tmp_path / "b.png",
                                HeadlineCfg(style="box", font_px=50))
    a = _alpha(big.path) > 127
    cols = np.flatnonzero(a.any(axis=0))
    assert abs((cols[0] + cols[-1]) / 2 - 540) <= 2
    assert big.height > small.height and big.font_px == 80


def test_voice_rules():
    tx = "he said youre poking me with that thing"
    assert headline_problems("Jason kept poking everyone with his sword 😭", ["Jason"], tx) == []
    bad = headline_problems("Jason's sword becomes a hassle, then comes chaos 😭", ["Jason"], tx)
    assert any("becomes a" in p for p in bad) and any("then comes" in p for p in bad)
    assert any("colon" in p for p in headline_problems("Jason: the epic sword fight 😭", ["Jason"], tx))
    assert any("words" in p for p in headline_problems("Jason poked people 😭", ["Jason"], tx))           # < 5 words
    assert headline_problems('"You\'re poking me" 😭', [], tx) == []                                        # verbatim
    assert any("word for word" in p for p in headline_problems('"Stop poking me bro" 😭', [], tx))
    assert any("max 6" in p for p in headline_problems('"he said youre poking me with that thing" 😭', [], tx))
    assert voice_problems("Watch as he trips; it's hilarious — lol")  # captions share the voice rules


def test_caption_gets_required_text_tags_and_disclosure_appended():
    b = CampaignBrief("c", 10, 20, ["#Tag"], ["@brand"], [], 3,
                      caption_format=CaptionFormat(disclosure_tag="#ad", required_mentions=["@other"], max_extra_hashtags=1))
    assert finalize_caption("He tripped over the cable", b) == "He tripped over the cable @brand @other\n#ad"
    assert finalize_tags(["#fyp", "#lol"], b) == ["#Tag", "#fyp"]


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _cand():
    return CandidateInfo(id=1, campaign="c", source_mode="file", edit_style="story", win_start=0, win_end=180, peak_t=90,
                         score=1, transcript="[80.0] Jason keeps poking everyone with the sword")


def _decision(hook):
    from clipper.select.base import Decision, SegmentOut

    return Decision(candidate_id=1, keep=True, start=70, end=92, hook=hook, caption="He would not stop.", hashtags=["#Tag"],
                    segments=[SegmentOut(start=70, end=80, role="setup"), SegmentOut(start=82, end=92, role="payoff")])


def test_voice_check_rewrites_low_scores_once():
    brief = {"c": CampaignBrief("c", 10, 60, ["#Tag"], [], [], 5, people=["Jason"])}
    rating = json.dumps({"ratings": [{"candidate_id": 1, "headline": 4, "caption": 8, "why": "sounds like a press release"}]})
    redo = json.dumps({"decisions": [{"candidate_id": 1, "keep": True, "start": 70, "end": 92,
                                      "hook": "Jason kept poking everyone with his sword 😭", "caption": "He would not stop",
                                      "hashtags": ["#Tag"], "ref_id": "", "segments": [
                                          {"start": 70, "end": 80, "role": "setup"}, {"start": 82, "end": 92, "role": "payoff"}]}]})
    p = FakeProvider([rating, redo])
    [d] = voice_check(p, [_decision("Jason wields his sword with a lot of energy today 😭")], [_cand()], brief)
    assert d.hook == "Jason kept poking everyone with his sword 😭" and "voice rewrite" in d.note
    assert "press release" in p.prompts[1]
    # good score: untouched, one call; rating failure: untouched
    p = FakeProvider([json.dumps({"ratings": [{"candidate_id": 1, "headline": 8, "caption": 9, "why": "ok"}]})])
    assert voice_check(p, [_decision("Jason kept poking everyone 😭")], [_cand()], brief)[0].hook == "Jason kept poking everyone 😭"
    p = FakeProvider([RuntimeError("down")])
    assert voice_check(p, [_decision("x 😭")], [_cand()], brief)[0].hook == "x 😭"


def test_legacy_render_headline_keys_are_migrated():
    cfg = AppConfig.model_validate({"render": {"headline_font": "/f.ttf", "headline_size": 52, "headline_max_chars": 26}})
    assert cfg.headline.font == "/f.ttf" and cfg.headline.font_px is None  # style defaults apply
    assert cfg.headline.effective().font_px == 54 and cfg.headline.model_copy(update={"style": "box"}).effective().font_px == 66


def test_preview_headline_png(tmp_path):
    from clipper.preview import preview_headline

    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path)}})
    out = preview_headline(cfg, REF2)
    im = Image.open(out)
    assert im.size == (1080, 1920) and out.parent.name == "preview"
