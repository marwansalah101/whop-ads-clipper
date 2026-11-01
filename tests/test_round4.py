"""Fallback stories, Title Case headlines, segment repair, long-VOD density, quota deferral,
ready-queue purge and reanalyze."""
import json
from pathlib import Path

import numpy as np
import pytest

from clipper import approval
from clipper.config import AppConfig
from clipper.db import dumps
from clipper.detect.variants import story_moments, story_target
from clipper.headline import headline_problems, normalize_case
from clipper.select.base import CampaignBrief, CandidateInfo, LLMProvider
from clipper.select.runner import funnel_line, llm_select
from clipper.story import StorySegment, repair_segments, segments_from_json, total_length, validate_segments
from clipper.transcribe import Segment, Word, segments_to_json
from clipper.worker import Worker

from .conftest import FakeTranscriber, file_campaign, make_video

WORDS = (frozenset({"gets", "scared", "by", "flying", "water", "bottle", "spicy", "chocolate", "challenge", "lacy", "it"}),
         frozenset({"Lacy", "It"}))


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append(prompt)
        return self.responses.pop(0)


# ------------------------------------------------------------------------------ headline case + repair
def test_title_case_headline_normalised_but_names_still_checked():
    h = normalize_case("Marlon Gets Scared By Flying Water Bottle 😭", ["Marlon"], "", WORDS)
    assert h == "Marlon gets scared by flying water bottle 😭" and headline_problems(h, ["Marlon"]) == []
    # Lacy is also a proper noun in the word list: it stays capitalised and is still checked as a name
    h = normalize_case("Marlon Gets Scared By Lacy's Bottle 😭", ["Marlon"], "", WORDS)
    assert "Lacy's" in h and any("Lacy" in p for p in headline_problems(h, ["Marlon"]))
    # sentence case is trusted as written; ALL CAPS emphasis is kept
    assert normalize_case("Marlon got scared by Lacy 😭", [], "", WORDS) == "Marlon got scared by Lacy 😭"
    assert normalize_case("Marlon Gets SO Scared By It 😭", ["Marlon"], "", WORDS) == "Marlon gets SO scared by it 😭"


def test_repair_fixes_llm_arithmetic_and_overlaps():
    segs = [StorySegment(100, 112, "setup"), StorySegment(110, 121, "escalation"), StorySegment(130, 140.5, "payoff")]
    fixed, notes = repair_segments(segs, 0, 180, 10, 60)
    assert validate_segments(fixed, 0, 180, 10, 60) == [] and fixed[-1] == StorySegment(130, 140.5, "payoff")
    assert any("trimmed" in n for n in notes) and any("overlap" in n for n in notes)
    fixed, notes = repair_segments([StorySegment(100, 104, "setup"), StorySegment(120, 125, "payoff")], 0, 180, 10, 60)
    assert validate_segments(fixed, 0, 180, 10, 60) == [] and 15 <= total_length(fixed) <= 25.3


# ------------------------------------------------------------------------------ fallback
def _cand(i, win=(0, 180)):
    words = [Word(t, t + 0.3, "word.") if int(t) % 5 == 4 else Word(t, t + 0.3, "word") for t in np.arange(40, 170, 0.5)]
    segs = [Segment(words[k].start, words[k + 9].end, "x", words[k:k + 10]) for k in range(0, len(words) - 10, 10)]
    return CandidateInfo(id=i, campaign="c", source_mode="file", edit_style="story", win_start=win[0], win_end=win[1],
                         peak_t=90, score=1.0, transcript="[80.0] Marlon screams when the bottle flies!", segments=segs)


def _dec(cid, segments, hook="Marlon screams as a bottle flies at his screen 😭"):
    return {"candidate_id": cid, "keep": True, "start": segments[0][0], "end": segments[-1][1], "hook": hook,
            "caption": "Big moment.", "hashtags": ["#Tag"], "ref_id": "",
            "segments": [{"start": a, "end": b, "role": r} for a, b, r in segments]}


def test_invalid_story_falls_back_to_single_segment_and_logs_why(caplog):
    brief = CampaignBrief("c", 10, 60, ["#Tag"], [], [], 5, people=["Marlon"])
    bad = _dec(1, [(70, 71, "setup"), (95, 95.5, "payoff")])          # slivers, total 1.5 s: not repairable
    p = FakeProvider([json.dumps({"decisions": [bad]}), json.dumps({"decisions": [bad]})])
    with caplog.at_level("WARNING"):
        [d] = llm_select(p, [_cand(1)], {"c": brief})
    assert d.keep and len(d.segments) == 1 and 15 <= d.end - d.start <= 25.3
    assert d.end == pytest.approx(95.5, abs=0.2)                       # ends on the selector's payoff
    assert d.hook == "Marlon screams as a bottle flies at his screen 😭"  # valid headline kept
    assert d.note.startswith("fallback: single segment") and "story:" in d.note
    assert "candidate 1 invalid -> story:" in caplog.text and "single-segment fallback" in caplog.text


def test_fallback_none_when_window_too_short():
    brief = CampaignBrief("c", 10, 60, ["#Tag"], [], [], 5)
    bad = _dec(1, [(1, 2, "setup"), (3, 4, "payoff")], hook="no")
    p = FakeProvider([json.dumps({"decisions": [bad]}), json.dumps({"decisions": [bad]})])
    [d] = llm_select(p, [_cand(1, win=(0, 8))], {"c": brief})
    assert not d.keep and d.note.startswith("invalid:")


def test_rerender_falls_back_instead_of_leaving_old_style(db, tmp_path, video60):
    from clipper.rerender import rerender_campaign

    cfg = AppConfig.model_validate({"llm": {"chain": ["codex_exec"]}, "campaigns": [{
        "name": "c", "campaign_url": "u", "source_mode": "file", "source": {"path": str(video60)},
        "rules": {"min_s": 10, "max_s": 20, "required_tags": ["#Tag"]}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    words = [Word(t, t + 0.3, "word") for t in np.arange(0, 60, 0.4)]
    tj = segments_to_json([Segment(w.start, w.end, w.text, [w]) for w in words])
    cand = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path=str(video60), win_start=0,
                     win_end=60, peak_t=30, transcript_json=tj, status="selected")
    clip = db.insert("clips", campaign_id=ids["c"], candidate_id=cand, source_key="file:1", media_path=str(video60),
                     start=20, end=35, abs_start=20, abs_end=35, edit_style="standard", hook="Old hook", caption="Old.",
                     hashtags_json=dumps(["#Tag"]), selector="t", status="rendered", render_path=str(tmp_path / "x.mp4"))
    drop = {"decisions": [{"candidate_id": clip, "keep": False, "start": None, "end": None, "hook": "", "caption": "",
                           "hashtags": [], "segments": [], "ref_id": ""}]}
    stats = rerender_campaign(db, cfg, "c", provider_factory=lambda c: [FakeProvider([json.dumps(drop)])])
    assert stats["rebuilt"] == 1 and stats["fallback"] == 1 and stats["kept_old"] == 0
    row = db.one("SELECT * FROM clips WHERE id = ?", (clip,))
    assert len(segments_from_json(row["segments_json"])) == 1 and row["story_note"].startswith("fallback: single")
    assert row["selector"].endswith("+fallback") and stats["clips"][0][1] == "1-segment fallback"


# ------------------------------------------------------------------------------ density
def test_long_vod_gets_a_candidate_every_8_minutes():
    dur, hop = 3 * 3600, 0.5
    rng = np.random.default_rng(1)
    rms = np.abs(rng.normal(0.05, 0.01, int(dur / hop)))
    rms[int(600 / hop):int(640 / hop)] = 0.6  # one very loud early moment must not hog the budget
    words = [Word(t, t + 0.3, "w") for t in np.arange(0, dur, 0.5)]
    segs = [Segment(words[i].start, words[i + 19].end, "x", words[i:i + 20]) for i in range(0, len(words) - 20, 20)]
    n = story_target(dur, 12, 8)
    assert n >= 18
    ms = story_moments(dur, rms, hop, [], segs, n, bucket_s=8 * 60)
    assert len(ms) == n
    half_hours = {int(m.peak // 1800) for m in ms}
    assert half_hours == set(range(6))                       # spread over the whole 3 h
    peaks = sorted(m.peak for m in ms)
    assert min(b - a for a, b in zip(peaks, peaks[1:])) >= 60  # distinct moments
    assert story_target(20 * 60, 12, 8) == 12                   # short sources keep max_variants


# ------------------------------------------------------------------------------ queue purge (item 4)
def _queued_clip(db, cid, media, render_style, owner_state=None, post_status="queued", tmp_path=None):
    render = tmp_path / f"r{str(render_style).replace('/', '_')}{owner_state}{post_status}.mp4"
    render.write_bytes(b"\0" * 100)
    cand = db.insert("candidates", campaign_id=cid, source_key="file:1", media_path=str(media), win_start=0, win_end=60)
    clip = db.insert("clips", campaign_id=cid, candidate_id=cand, source_key="file:1", media_path=str(media), start=0,
                     end=20, abs_start=0, abs_end=20, edit_style="story", hook="He got scared 😭", caption="c",
                     hashtags_json="[]", selector="t", status="rendered", render_path=str(render),
                     render_style=render_style, owner_state=owner_state)
    for p in ("youtube", "instagram"):
        db.insert("posts", clip_id=clip, platform=p, status=post_status if p == "youtube" else "queued")
    return clip


def test_purge_old_style_and_unapproved_queue(db, tmp_path, video60):
    cfg = AppConfig.model_validate({"campaigns": [{"name": "c", "campaign_url": "u", "source_mode": "file",
                                                   "source": {"url": "https://x"}, "allowed_platforms": ["youtube", "instagram"]}]})
    ids = db.sync_campaigns(cfg.campaigns)
    camp = cfg.campaigns[0]
    old = _queued_clip(db, ids["c"], video60, None, tmp_path=tmp_path)                    # pre-headline render
    split = _queued_clip(db, ids["c"], video60, "split", tmp_path=tmp_path)
    unapproved = _queued_clip(db, ids["c"], video60, "headline/plain", tmp_path=tmp_path)  # queued before approval
    approved = _queued_clip(db, ids["c"], video60, "headline/plain", owner_state="approved", tmp_path=tmp_path)
    boxed = _queued_clip(db, ids["c"], video60, "headline", owner_state="approved", tmp_path=tmp_path)  # box era
    posted = _queued_clip(db, ids["c"], video60, None, post_status="published", tmp_path=tmp_path)
    stats = approval.purge_queue(db, cfg, camp)
    assert stats == {"old_style": 3, "to_approval": 1}  # pre-headline, split, and the box-style render

    def statuses(clip):
        return sorted(r["status"] for r in db.all("SELECT status FROM posts WHERE clip_id = ?", (clip,)))

    assert statuses(old) == statuses(split) == statuses(unapproved) == statuses(boxed) == ["discarded", "discarded"]
    assert statuses(approved) == ["queued", "queued"]
    assert statuses(posted) == ["published", "queued"]                                    # posted clips untouched
    assert db.scalar("SELECT owner_state FROM clips WHERE id = ?", (unapproved,)) == "pending"
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind = 'approval'") == 1
    # approving puts the discarded rows back in the queue
    assert "approved" in approval.approve(db, cfg, unapproved)
    assert statuses(unapproved) == ["queued", "queued"]


# ------------------------------------------------------------------------------ reanalyze
@pytest.fixture(scope="module")
def video200(media_dir):
    return make_video(media_dir / "src200.mp4", duration=200, size="320x180", loud_at=120)


def test_reanalyze_replaces_unposted_and_respects_max_reposts(tmp_cfg, db, video200, tmp_path):
    cfgm = tmp_cfg([file_campaign(video200, max_variants=3, rules={"min_s": 10, "max_s": 30})])
    cfg = cfgm.get()
    ids = db.sync_campaigns(cfg.campaigns)
    cid = ids["trailer"]
    # the source as the old pipeline left it: analysed, 3 clips (posted, owner-approved, queued unapproved)
    words = [Word(t, t + 0.3, "word.") if int(t) % 6 == 5 else Word(t, t + 0.3, "word") for t in np.arange(0, 200, 0.4)]
    tseg = [Segment(words[i].start, words[i + 9].end, "x", words[i:i + 10]) for i in range(0, len(words) - 10, 10)]
    ap = tmp_path / "src.json"
    ap.write_text(json.dumps({"cuts": [], "transcript": json.loads(segments_to_json(tseg))}))
    src = db.insert("sources", campaign_id=cid, kind="file", uri=str(video200), local_path=str(video200),
                    status="analyzed", duration=200.0, transcript_path=str(ap))
    key = f"file:{src}"

    def old_clip(peak, owner_state=None, post_status="queued"):
        cand = db.insert("candidates", campaign_id=cid, source_id=src, source_key=key, media_path=str(video200),
                         win_start=peak - 20, win_end=peak + 20, peak_t=peak, status="selected",
                         signals_json=dumps({"var_start": peak - 10, "var_end": peak + 10}))
        clip = db.insert("clips", campaign_id=cid, candidate_id=cand, source_key=key, media_path=str(video200),
                         start=peak - 10, end=peak + 10, abs_start=peak - 10, abs_end=peak + 10, edit_style="standard",
                         hook="Old", caption="Old.", hashtags_json=dumps(["#Trailer"]), selector="t", status="rendered",
                         render_path=str(tmp_path / f"old{peak}.mp4"), owner_state=owner_state)
        db.insert("posts", clip_id=clip, platform="youtube", status=post_status)
        return clip

    posted, approved_c, queued = old_clip(30, post_status="published"), old_clip(100, owner_state="approved"), old_clip(170)
    dropped = db.insert("candidates", campaign_id=cid, source_id=src, source_key=key, media_path=str(video200),
                        win_start=150, win_end=190, peak_t=170, status="dropped")  # an old quota drop
    from clipper.reanalyze import reanalyze

    dry = reanalyze(db, cfg, "trailer", source_id=src, dry_run=True)
    assert dry["sources"][0]["keep"] == [posted, approved_c] and dry["sources"][0]["discard"] == [queued]
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [], startup=False)
    res = reanalyze(db, cfg, "trailer", worker=w, source_id=src, provider_factory=lambda c: [])
    s = res["sources"][0]
    # kept clips and their posts are untouched; the unapproved one is gone from the queue
    for clip in (posted, approved_c):
        assert db.scalar("SELECT status FROM clips WHERE id = ?", (clip,)) == "rendered"
    assert db.one("SELECT status, reject_reason FROM clips WHERE id = ?", (queued,))["reject_reason"] == "discarded by reanalyze"
    assert db.scalar("SELECT status FROM posts WHERE clip_id = ?", (queued,)) == "discarded"
    assert db.scalar("SELECT status FROM posts WHERE clip_id = ?", (posted,)) == "published"
    assert db.scalar("SELECT status FROM candidates WHERE id = ?", (dropped,)) == "superseded"
    # new moments never land on a kept clip's moment (max_reposts 1)
    new = db.all("SELECT * FROM candidates WHERE source_key = ? AND status NOT IN ('superseded') AND id > ?", (key, dropped))
    assert new and s["detected"] == len(new)
    assert all(min(abs(r["peak_t"] - 30), abs(r["peak_t"] - 100)) >= 60 for r in new)
    assert s["selection"]["kept"] >= 1
    clips = db.all("SELECT * FROM clips WHERE source_key = ? AND id > ? AND status = 'selected'", (key, queued))
    assert clips and all(c["edit_style"] == "story" for c in clips)
    assert db.scalar("SELECT COUNT(*) FROM candidates WHERE status = 'hold'") == 0
    assert s["funnel"].startswith(f"{key}: detected") and "selected" in s["funnel"]


def test_funnel_line_counts_stages(db):
    cfg = AppConfig.model_validate({"campaigns": [{"name": "c", "campaign_url": "u", "source_mode": "file",
                                                   "source": {"url": "https://x"}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    for st in ("ready", "dropped", "selected", "selected", "selected", "superseded"):
        db.insert("candidates", campaign_id=ids["c"], source_key="file:9", media_path="/x", win_start=0, win_end=9, status=st)
    for st, reason in (("rendered", None), ("rejected", "moment already clipped 1 time(s) (max_reposts 1)"),
                       ("selected", None)):
        db.insert("clips", campaign_id=ids["c"], candidate_id=1, source_key="file:9", media_path="/x", start=0, end=9,
                  abs_start=0, abs_end=9, edit_style="story", hook="h", caption="c", hashtags_json="[]", selector="t",
                  status=st, reject_reason=reason)
    line = funnel_line(db, "file:9")
    assert line.startswith("file:9: detected 5 (1 waiting) -> selected 3 (1 dropped by selector, 0 fallback)")
    assert "gated 1 (rejected: 1 max_reposts; 1 not gated yet) -> rendered 1" in line
