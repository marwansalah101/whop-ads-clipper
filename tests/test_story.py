"""Phase 2: story editing, headline style render, caption sync, story selection, rerender."""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from clipper import media, story_render
from clipper.config import AppConfig, RenderCfg
from clipper.db import dumps
from clipper.headline import headline_problems, render_headline, wrap_balanced
from clipper.select.base import CampaignBrief, CandidateInfo, LLMProvider
from clipper.select.runner import llm_select, run_selection
from clipper.story import (StorySegment, heuristic_story, refine, segments_from_json, snap_to_words, story_range,
                           total_length, validate_segments)
from clipper.story_render import StoryRenderJob, caption_cards, render_story
from clipper.transcribe import Segment, Word, segments_to_json
from clipper.worker import Worker

from .conftest import FakeTranscriber, file_campaign

FAST = RenderCfg(story_preset="ultrafast", story_crf=30)


def _stream_durations(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(path)],
                         capture_output=True, check=True).stdout
    return {s["codec_type"]: float(s["duration"]) for s in json.loads(out)["streams"]}


@pytest.fixture(scope="session")
def beep_video(media_dir):
    """60 s, silent except a loud tone at source t=30..31 (an unmistakable caption anchor)."""
    p = media_dir / "beep.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=25:duration=60", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=60", "-filter_complex",
                    "[1:a]volume='if(between(t,30,31),0.9,0)':eval=frame[a]", "-map", "0:v", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)],
                   check=True, capture_output=True)
    return p


class BeepTranscriber:
    """Returns the word 'beep' where the audio it is given is loud -- in THAT audio's timeline."""

    def __init__(self):
        self.durations = []

    def transcribe(self, wav_path):
        with wave.open(str(wav_path)) as w:
            rate, n = w.getframerate(), w.getnframes()
            a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(float) / 32768
        self.durations.append(n / rate)
        loud = np.flatnonzero(np.abs(a) > 0.03)  # lavfi sine peaks at 1/8
        if not len(loud):
            return []
        t0, t1 = loud[0] / rate, loud[-1] / rate
        words = [Word(t0, t0 + 0.4, "loud"), Word(t0 + 0.45, t1, "beep")]
        return [Segment(t0, t1, "loud beep", words)]


# ------------------------------------------------------------------------------ segments
def test_validate_segments_rules():
    ok = [StorySegment(10, 16, "setup"), StorySegment(20, 27, "escalation"), StorySegment(30, 36, "payoff")]
    assert validate_segments(ok, 0, 180, 10, 60) == []
    assert story_range(10, 60) == (15, 25)
    assert story_range(30, 60) == (30, 60)  # campaign min/max wins when they don't overlap 15-25
    probs = validate_segments([StorySegment(20, 27, "setup"), StorySegment(10, 16, "payoff")], 0, 180, 10, 60)
    assert any("order" in p for p in probs)
    probs = validate_segments([StorySegment(10, 20, "setup"), StorySegment(19, 21, "payoff")], 0, 180, 10, 60)
    assert any("overlap" in p for p in probs)
    probs = validate_segments([StorySegment(10, 25, "setup"), StorySegment(30, 31, "payoff")], 0, 180, 10, 60)
    assert any("shorter than 1.2" in p for p in probs)
    assert any("segments" in p for p in validate_segments([StorySegment(0, 20, "setup")], 0, 180, 10, 60))
    assert any("total" in p for p in validate_segments([StorySegment(0, 5, "setup"), StorySegment(6, 10, "payoff")],
                                                        0, 180, 10, 60))
    assert any("outside window" in p for p in validate_segments(ok, 12, 180, 10, 60))
    assert any("role" in p for p in validate_segments([StorySegment(10, 18, "intro"), StorySegment(20, 28, "payoff")],
                                                       0, 180, 10, 60))


def test_refine_snaps_cuts_to_word_boundaries():
    words = [Word(9.8, 10.4, "hello"), Word(15.7, 16.3, "there")]
    assert snap_to_words(10.0, words, True) == pytest.approx(9.72)
    assert snap_to_words(16.0, words, False) == pytest.approx(16.38)
    out = refine([StorySegment(10.0, 16.0, "setup"), StorySegment(16.2, 24, "payoff")], words)
    assert out[0].start == pytest.approx(9.72) and out[0].end == pytest.approx(16.38)
    assert out[1].start >= out[0].end  # never overlaps after snapping


def test_heuristic_story_is_valid():
    words = [Word(i * 0.4, i * 0.4 + 0.3, f"w{i}") for i in range(300)]
    segs = [Segment(words[i].start, words[i + 9].end, "x", words[i:i + 10]) for i in range(0, 300, 10)]
    st = heuristic_story(0, 150, 80, segs, 10, 60)
    assert validate_segments(st, 0, 150, 10, 60) == []
    assert st[-1].role == "payoff"


# ------------------------------------------------------------------------------ headline
def test_headline_image_and_rules(tmp_path):
    text = "Marlon got scared seeing Lacy's water bottle fly on the screen 😭🙏"
    assert len(wrap_balanced(text, 26, 3)) == 3
    img = render_headline(text, tmp_path / "h.png", width=1080)
    from PIL import Image

    im = Image.open(img.path)
    assert im.size == (1080, img.height) and im.mode == "RGBA" and len(img.lines) == 3
    assert im.getpixel((540, img.height // 2))[3] == 255  # opaque white box in the middle
    assert im.getpixel((2, 2))[3] == 0                   # transparent outside the boxes
    assert headline_problems(text, ["Marlon", "Lacy"]) == []
    assert any("name" in p for p in headline_problems(text, []))          # names only from campaign.people
    assert any("emoji" in p for p in headline_problems("Marlon got scared by the bottle on screen", ["Marlon"]))
    assert any("emoji" in p for p in headline_problems("Marlon got scared by the bottle on screen 👍", ["Marlon"]))
    assert any("CAPS" in p for p in headline_problems("Marlon got SO SCARED by the bottle 😭", ["Marlon"]))
    assert any("vague" in p for p in headline_problems("Wait for it, this streamer is about to lose it 😭", []))
    assert headline_problems('"I am not doing this again" 💀', []) == []


# ------------------------------------------------------------------------------ render + captions
def test_story_render_dims_and_av_length(tmp_path, video60):
    segs = [StorySegment(2, 7.5, "setup"), StorySegment(12, 18, "reaction", 1.3, 0.3, 0.4),
            StorySegment(25, 31.2, "payoff"), StorySegment(40, 42, "reveal", 0.85)]
    job = StoryRenderJob(str(video60), segs, "This streamer got scared by a bottle on screen 😭", str(tmp_path / "s.mp4"),
                         src_w=640, src_h=360, src_fps=25)
    info = render_story(job, FAST)
    total = total_length(segs)
    assert (info.width, info.height) == (1080, 1920) and info.has_audio
    d = _stream_durations(job.out_path)
    assert d["video"] == pytest.approx(total, abs=0.08)
    assert d["audio"] == pytest.approx(total, abs=0.08)  # crossfades never shorten the audio
    assert abs(d["audio"] - d["video"]) <= 2 / 25 + 0.03


def test_story_layout_headline_overlaps_foreground():
    cfg = RenderCfg()
    from clipper.config import HeadlineCfg

    job = StoryRenderJob("x", [StorySegment(0, 5)], "h", "o", src_w=1920, src_h=1080, headline_cfg=HeadlineCfg(style="box"))
    L = story_render.layout(job, cfg, block_bottom=200)
    assert (L["fg_w"], L["fg_h"]) == (1080, 608)
    assert L["center_y"] == pytest.approx(0.52 * 1920)
    assert L["headline_y"] + 200 == pytest.approx(L["fg_top"] + 12, abs=1)  # block bottom 12 px over the video


def test_captions_come_from_final_clip_audio_not_source(tmp_path, beep_video, monkeypatch):
    """Source beep at t=30; story = [25,32] + [40,45] -> on the final timeline the beep is at 5 s, not 30 s."""
    seen = {}
    real = story_render.captions_ass

    def spy(cards, cfg):
        seen["cards"] = cards
        return real(cards, cfg)

    monkeypatch.setattr(story_render, "captions_ass", spy)
    segs = [StorySegment(25, 32, "setup"), StorySegment(40, 45, "payoff")]
    tr = BeepTranscriber()
    job = StoryRenderJob(str(beep_video), segs, "This streamer heard a very loud beep 😳", str(tmp_path / "c.mp4"),
                         src_w=640, src_h=360, src_fps=25, captions=[])
    render_story(job, FAST, transcriber=tr)
    assert tr.durations and tr.durations[0] == pytest.approx(total_length(segs), abs=0.1)  # only the final clip
    cards = seen["cards"]
    assert cards and cards[0][0] == pytest.approx(5.0, abs=0.15)
    assert all(e <= total_length(segs) + 0.01 for _, e, _ in cards)


def test_caption_cards_group_without_overlap_or_repeats():
    ws = [Word(0.0, 0.3, "so"), Word(0.35, 0.6, "I"), Word(0.65, 0.9, "said"), Word(0.95, 1.2, "no."),
          Word(1.25, 1.5, "and"), Word(1.55, 1.8, "then"), Word(1.85, 2.1, "he"), Word(2.15, 2.4, "left"),
          Word(2.45, 2.7, "the"), Word(2.75, 3.0, "room"), Word(5.0, 5.3, "wow"), Word(5.35, 5.6, "wow"),
          Word(5.65, 5.9, "wow"), Word(5.95, 6.2, "wow"), Word(6.25, 6.5, "wow"), Word(6.55, 6.8, "wow"),
          Word(6.85, 7.1, "wow"), Word(7.15, 7.4, "wow")]
    cards = caption_cards(ws, total=8.0)
    for (s0, e0, _), (s1, _e1, _) in zip(cards, cards[1:]):
        assert e0 <= s1 + 1e-6  # no overlapping cards
    texts = [t for _, _, t in cards]
    assert all(a.lower() != b.lower() for a, b in zip(texts, texts[1:]))  # no repeated consecutive cards
    assert all(1 <= len(t.split()) <= 4 for t in texts)
    assert texts[0] == "so I said no."


# ------------------------------------------------------------------------------ selection
class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def _story_cand(i):
    return CandidateInfo(id=i, campaign="c", source_mode="file", edit_style="story", win_start=0, win_end=180,
                         peak_t=90, score=1.0, transcript="[80.0] Marlon screams when the bottle flies at the screen!",
                         intensity="0123456789")


def _story_dec(cid, hook):
    return {"candidate_id": cid, "keep": True, "start": 70, "end": 100, "hook": hook, "caption": "Big moment.",
            "hashtags": ["#Tag"], "ref_id": "ref1",
            "segments": [{"start": 70, "end": 78, "role": "setup"}, {"start": 84, "end": 92, "role": "reaction"},
                         {"start": 95, "end": 100, "role": "payoff"}]}


def test_story_selection_regenerates_failing_candidate_once_then_falls_back():
    brief = CampaignBrief("c", 10, 60, ["#Tag"], [], [], 5, people=["Marlon"])
    good = _story_dec(1, "Marlon screams as a bottle flies at his screen 😭")
    bad = _story_dec(2, "You won't believe what happens next")
    p = FakeProvider([json.dumps({"decisions": [good, bad]}), json.dumps({"decisions": [bad]})])
    ds = {d.candidate_id: d for d in llm_select(p, [_story_cand(1), _story_cand(2)], {"c": brief})}
    assert ds[1].keep and ds[1].ref_id == "ref1" and len(ds[1].segments) == 3
    assert ds[1].start == 70 and ds[1].end == 100
    # still a vague headline after regeneration: the (valid) story is kept with a rule-following headline
    assert ds[2].keep and len(ds[2].segments) == 3 and "you won't believe" not in ds[2].hook.lower()
    assert ds[2].note.startswith("fallback: rule-following headline") and "vague hook" in ds[2].note
    assert len(p.prompts) == 2 and '"candidate_id": 2' in p.prompts[1] and '"candidate_id": 1' not in p.prompts[1]
    assert "intensity" in p.prompts[0] and "HEADLINE" in p.prompts[0]


def test_story_selection_creates_clip_with_segments(db):
    cfg = AppConfig.model_validate({"llm": {"chain": ["codex_exec"]}, "campaigns": [{
        "name": "c", "campaign_url": "https://whop.com/c", "source_mode": "file", "source": {"url": "https://x/a.mp4"},
        "people": ["Marlon"], "rules": {"min_s": 10, "max_s": 60, "required_tags": ["#Tag"]}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    words = [Word(60 + i * 0.5, 60 + i * 0.5 + 0.4, "word") for i in range(80)]
    tj = segments_to_json([Segment(60, 100, "Marlon screams when the bottle flies", words)])
    cid = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path="/missing.mp4", win_start=0,
                    win_end=180, peak_t=90, edit_style="story", transcript_json=tj, status="ready")
    d = _story_dec(cid, "Marlon screams as a bottle flies at his screen 😭")
    stats = run_selection(db, cfg, provider_factory=lambda c: FakeProvider([json.dumps({"decisions": [d]})]))
    assert stats["kept"] == 1
    clip = db.one("SELECT * FROM clips")
    segs = segments_from_json(clip["segments_json"])
    assert len(segs) == 3 and clip["ref_id"] == "ref1" and clip["edit_style"] == "story"
    assert [s.zoom for s in segs] == [1.0, 1.3, 1.0]  # reaction zoomed in
    assert clip["start"] == segs[0].start and clip["end"] == segs[-1].end
    assert clip["word_count"] > 0


# ------------------------------------------------------------------------------ worker + rerender
@pytest.mark.slow
def test_worker_story_end_to_end(tmp_cfg, db, video60):
    cfgm = tmp_cfg([file_campaign(video60, max_variants=2, max_clips_per_day=2, require_approval=False)])  # auto = headline
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [10.0, 20.0, 30.0])
    for _ in range(40):
        if not w.tick():
            break
    cands = db.all("SELECT * FROM candidates")
    assert cands and all(c["edit_style"] == "story" for c in cands)
    assert json.loads(cands[0]["signals_json"])["intensity"]
    clip = db.one("SELECT * FROM clips WHERE status = 'rendered'")
    assert clip is not None, [dict(c) for c in db.all("SELECT id, status, reject_reason FROM clips")]
    assert clip["render_style"] == "headline/plain" and len(segments_from_json(clip["segments_json"])) >= 2
    info = media.probe(clip["render_path"])
    assert (info.width, info.height) == (1080, 1920)


def test_rerender_never_reposts_published_clips(db, tmp_path, video60):
    from clipper.rerender import rerender_campaign

    cfg = AppConfig.model_validate({"llm": {"chain": ["heuristic"]}, "campaigns": [{
        "name": "c", "campaign_url": "https://whop.com/c", "source_mode": "file", "source": {"path": str(video60)},
        "rules": {"min_s": 10, "max_s": 20, "required_tags": ["#Tag"]}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    words = [Word(i * 0.4, i * 0.4 + 0.3, "word") for i in range(150)]
    tj = segments_to_json([Segment(w.start, w.end, w.text, [w]) for w in words])
    clips = {}
    for name, post_status in (("published", "published"), ("queued", "queued"), ("handoff", "handoff_sent")):
        cand = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path=str(video60), win_start=0,
                         win_end=60, peak_t=30, transcript_json=tj, status="selected")
        clip = db.insert("clips", campaign_id=ids["c"], candidate_id=cand, source_key="file:1", media_path=str(video60),
                         start=20, end=35, abs_start=20, abs_end=35, edit_style="standard", hook="Old hook",
                         caption="Old.", hashtags_json=dumps(["#Tag"]), selector="t", status="rendered",
                         render_path=str(tmp_path / f"{name}.mp4"))
        db.insert("posts", clip_id=clip, platform="youtube", status=post_status)
        clips[name] = clip
    dry = rerender_campaign(db, cfg, "c", dry_run=True)
    assert dry["clip_ids"] == [clips["queued"]] and dry["skipped_posted"] == 2
    stats = rerender_campaign(db, cfg, "c", provider_factory=lambda c: [])
    assert stats["rebuilt"] == 1
    for name in ("published", "handoff"):
        row = db.one("SELECT * FROM clips WHERE id = ?", (clips[name],))
        assert row["status"] == "rendered" and row["hook"] == "Old hook" and row["segments_json"] is None
        assert db.scalar("SELECT COUNT(*) FROM posts WHERE clip_id = ?", (clips[name],)) == 1
    row = db.one("SELECT * FROM clips WHERE id = ?", (clips["queued"],))
    assert row["status"] == "selected" and row["edit_style"] == "story" and row["segments_json"]
    # out of the ready queue until the new render is approved/queued again
    assert [r["status"] for r in db.all("SELECT status FROM posts WHERE clip_id = ?", (clips["queued"],))] == ["discarded"]


def test_captions_config_accepts_yaml_booleans():
    base = {"name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x"}}
    assert AppConfig.model_validate({"campaigns": [{**base, "captions": False}]}).campaigns[0].captions == "off"
    assert AppConfig.model_validate({"campaigns": [{**base, "captions": True}]}).campaigns[0].captions == "words"
    assert AppConfig.model_validate({"campaigns": [base]}).campaigns[0].effective_layout() == "headline"
