"""Phase 3: style knowledge base, addref, campaign brief + caption rules, max_reposts, approval, music guard."""
import json
from pathlib import Path

import pytest
import yaml

from clipper import approval, style_kb
from clipper.analytics.features import features
from clipper.bot import Bot
from clipper.config import AppConfig, CaptionFormat
from clipper.db import dumps
from clipper.select.base import (CampaignBrief, CandidateInfo, LLMProvider, build_prompt, caption_problems,
                                 check_decision, Decision)
from clipper.select.codex_exec import CodexExecProvider
from clipper.select.heuristic import heuristic_decisions
from clipper.select.runner import llm_select
from clipper.story_render import MUSIC_MIN_UNDER_DB, music_gain_db, music_mix_filter
from clipper.worker import Worker

from .conftest import FakeTranscriber, file_campaign
from .helpers import FakeTelegram
from .test_poster import Mgr

OWNER = 555
FMT = CaptionFormat(disclosure_tag="#ad", required_mentions=["@brand"], max_extra_hashtags=2,
                    caption_examples=["He really said that on stream. @brand"], hook_examples=["X got scared seeing Y 😭"])


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.images = []

    def complete(self, prompt, schema, images=()):
        self.prompts.append(prompt)
        self.images.append(tuple(images))
        return self.responses.pop(0)


class TG(FakeTelegram):
    def __init__(self, src=None):
        super().__init__()
        self.src = src

    def send_photo(self, chat_id, path, caption="", buttons=None):
        self.sent.append(("photo", chat_id, str(path), caption))
        return 1

    def download_file(self, file_id, dest):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(Path(self.src).read_bytes())
        return Path(dest)


# ------------------------------------------------------------------------------ captions
def test_caption_rules():
    ok = "Marlon lost it when the bottle flew. @brand\n#ad"
    assert caption_problems(ok, ["#Tag", "#fyp"], ["#Tag"], FMT) == []
    assert any("mention" in p for p in caption_problems("No mention here\n#ad", [], [], FMT))
    assert any("own line" in p for p in caption_problems("Text @brand #ad", [], [], FMT))
    assert any("own line" in p for p in caption_problems("#ad\nText @brand", [], [], FMT))
    assert any("extra hashtags" in p for p in caption_problems(ok, ["#Tag", "#a", "#b", "#c"], ["#Tag"], FMT))
    inline = CaptionFormat(disclosure_tag="#ad", disclosure_own_line=False)
    assert caption_problems("Big moment #ad", [], [], inline) == []
    assert caption_problems("#ad", [], [], inline)


def _brief(**kw):
    return CampaignBrief("c", 10, 20, ["#Tag"], [], [], 3, brief="Promote the new season. Keep it family friendly.",
                         caption_format=FMT, **kw)


def _cand(i):
    return CandidateInfo(id=i, campaign="c", source_mode="file", edit_style="standard", win_start=0, win_end=40,
                         peak_t=20, score=1.0, transcript="[1.0] What a moment this is! [3.0] It was wild.")


def test_prompt_has_brief_caption_rules_and_examples():
    p = build_prompt([_cand(1)], {"c": _brief()})
    assert "Promote the new season" in p and "@brand" in p and "#ad" in p
    assert "He really said that on stream" in p and "X got scared seeing Y" in p


def test_heuristic_caption_follows_caption_format():
    ds = heuristic_decisions([_cand(1)], {"c": _brief()})
    d = ds[0]
    assert d.keep and caption_problems(d.caption, d.hashtags, ["#Tag"], FMT) == []
    _, probs = check_decision(d, _cand(1), _brief())
    assert probs == []


def test_failing_caption_regenerated_once_then_dropped():
    bad = {"candidate_id": 1, "keep": True, "start": 5, "end": 20, "hook": "What a moment", "caption": "No tag",
           "hashtags": ["#Tag"], "segments": [], "ref_id": ""}
    good = dict(bad, candidate_id=2, caption="Huge. @brand\n#ad")
    p = FakeProvider([json.dumps({"decisions": [bad, good]}), json.dumps({"decisions": [bad]})])
    ds = {d.candidate_id: d for d in llm_select(p, [_cand(1), _cand(2)], {"c": _brief()})}
    assert ds[2].keep and not ds[1].keep
    assert "disclosure" in p.prompts[1] and "mention" in p.prompts[1]


# ------------------------------------------------------------------------------ gate
def test_gate_enforces_caption_format(db, video60):
    from clipper.gate import gate_clip

    cfg = AppConfig.model_validate({"campaigns": [{
        "name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x"},
        "rules": {"min_s": 10, "max_s": 20, "required_tags": ["#Tag"]},
        "caption_format": {"disclosure_tag": "#ad", "required_mentions": ["@brand"]}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    cand = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path=str(video60), win_start=0, win_end=30)

    def clip(caption):
        cid = db.insert("clips", campaign_id=ids["c"], candidate_id=cand, source_key="file:1", media_path=str(video60),
                        start=25, end=40, abs_start=25, abs_end=40, edit_style="standard", hook="h", caption=caption,
                        hashtags_json=dumps(["#Tag"]), selector="t", transcript_text="x")
        return dict(db.one("SELECT * FROM clips WHERE id = ?", (cid,)))

    r = gate_clip(db, cfg, clip("Big moment"), cfg.campaigns[0], silence_fn=lambda *a, **k: 0.0)
    assert not r.ok and "mention" in r.reason
    assert gate_clip(db, cfg, clip("Big moment @brand\n#ad"), cfg.campaigns[0], silence_fn=lambda *a, **k: 0.0).ok


# ------------------------------------------------------------------------------ style KB
def test_style_kb_prompt_context_and_relevance(tmp_path):
    cfg = AppConfig.model_validate({"paths": {"data_dir": str(tmp_path)}, "campaigns": [{
        "name": "c", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x"}}]})
    kb = style_kb.load_kb(cfg)
    assert {"ref1", "ref2", "ref3", "ref4"} <= {r["id"] for r in kb["refs"]}
    top = style_kb.relevant_refs(kb["refs"], "the robot swings and punches him while they dance", k=3)
    assert top[0]["id"] == "ref1" and len(top) == 3
    cand = CandidateInfo(id=1, campaign="c", source_mode="file", edit_style="story", win_start=0, win_end=60,
                         peak_t=30, score=1, transcript="[1.0] the robot is dancing and swings at him")
    ctx = style_kb.prompt_context(cfg, [cand])
    assert "STYLE GUIDE" in ctx and "headline" in ctx and '"id": "ref1"' in ctx
    assert "never invent names" in ctx  # headline_rules from the yaml
    assert ctx.count('"id": "ref') == 3
    assert style_kb.clean_ref_id(cfg, "ref2") == "ref2" and style_kb.clean_ref_id(cfg, "made-up") is None


def test_ref_cap_never_drops_manual_refs():
    repo = [{"id": f"r{i}"} for i in range(4)]
    local = [{"id": f"m{i}", "source": "manual"} for i in range(20)] + \
            [{"id": f"own{i}", "source": "own", "views": i * 100} for i in range(10)]
    dropped = style_kb.enforce_cap(local, repo, cap=30)
    assert len(repo) + len(local) == 30
    assert all(d["source"] == "own" for d in dropped) and [d["id"] for d in dropped] == ["own0", "own1", "own2", "own3"]
    only_manual = [{"id": f"m{i}", "source": "manual"} for i in range(40)]
    assert style_kb.enforce_cap(only_manual, repo, cap=30) == [] and len(only_manual) == 40


def test_codex_attaches_images_before_prompt_argument(tmp_path):
    from clipper.config import CodexCfg

    cmd = CodexExecProvider(CodexCfg()).build_cmd(tmp_path / "s.json", tmp_path / "o.json", ("/x/strip.jpg",))
    assert cmd[1] == "exec" and cmd[2] == "--image=/x/strip.jpg" and cmd[-1] == "-"


def test_codex_falls_back_to_text_only_when_image_flag_unknown(tmp_path):
    from clipper.config import CodexCfg
    import subprocess

    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        if any(c.startswith("--image") for c in cmd):
            return subprocess.CompletedProcess(cmd, 2, b"", b"error: unexpected argument '--image' found")
        out = cmd[cmd.index("--output-last-message") + 1]
        Path(out).write_text('{"ok": true}')
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    raw = CodexExecProvider(CodexCfg(), runner=runner).complete("p", {}, images=("/x.jpg",))
    assert raw == '{"ok": true}' and len(calls) == 2 and not any(c.startswith("--image") for c in calls[1])


def _kb_cfg(tmp_path, video, **camp):
    return AppConfig.model_validate({"paths": {"data_dir": str(tmp_path / "data")}, "llm": {"chain": ["heuristic"]},
                                     "campaigns": [file_campaign(video, **camp)]})


def test_addref_draft_then_approve_in_telegram(db, tmp_path, video60):
    cfg = _kb_cfg(tmp_path, video60)
    draft = {"source_type": "test pattern", "headline": "Robot punched him mid-dance 💀", "headline_pattern": "<X> punched <Y> 💀",
             "story": "dance -> punch -> fall", "edit": {"duration_s": 60, "cuts": "3", "zoom": "wide", "ending": "fall"},
             "why_it_works": "escalation"}
    prov = FakeProvider([json.dumps(draft)])
    entry = style_kb.add_draft(db, cfg, str(video60), "robot clip", providers=[prov])
    assert entry["status"] == "draft" and entry["id"] == "ref5" and entry["story"] == "dance -> punch -> fall"
    assert prov.images[0] and prov.images[0][0].endswith("ref5.jpg")  # keyframe strip attached
    assert Path(cfg.data_dir / "refs" / "ref5.jpg").is_file() and Path(entry["video"]).is_file()
    assert "ref5" not in style_kb.ref_ids(cfg)  # drafts are not used in prompts
    n = db.one("SELECT * FROM notifications WHERE kind = 'ref'")
    assert "ref:ok:ref5" in n["buttons_json"] and n["file_path"].endswith(".jpg")
    tg = TG()
    bot = Bot(Mgr(cfg), db, tg, OWNER)
    tg.updates = [{"update_id": 1, "callback_query": {"id": "c1", "data": "ref:ok:ref5",
                                                      "message": {"message_id": 9, "chat": {"id": OWNER}}}}]
    bot.poll_updates(0)
    assert "ref5" in style_kb.ref_ids(cfg)
    bot.deliver_pending(1e10)
    assert any(s[0] == "photo" for s in tg.sent)  # the strip goes out as a photo, not a video


def test_bot_addref_video_goes_through_inbox(db, tmp_path, video60):
    cfg = _kb_cfg(tmp_path, video60)
    tg = TG(src=video60)
    bot = Bot(Mgr(cfg), db, tg, OWNER)
    tg.updates = [{"update_id": 1, "message": {"message_id": 77, "chat": {"id": OWNER}, "caption": "/addref spicy challenge",
                                                "video": {"file_id": "F", "file_size": 1000}}}]
    bot.poll_updates(0)
    job = style_kb.next_inbox_job(cfg)
    assert job is not None and job.notes == "spicy challenge" and job.video.is_file()
    # too big for the bot API
    tg.updates = [{"update_id": 2, "message": {"message_id": 78, "chat": {"id": OWNER}, "caption": "/addref",
                                                "video": {"file_id": "G", "file_size": 30 * 1024 * 1024}}}]
    bot.poll_updates(0)
    assert "20 MB" in tg.sent[-1][2]
    entry = style_kb.process_inbox_job(db, cfg, job, providers=[])
    assert entry["status"] == "draft" and entry["notes"] == "spicy challenge"
    assert style_kb.next_inbox_job(cfg) is None


def test_weekly_own_refs(db, tmp_path, video60, monkeypatch):
    from clipper.analytics import score as score_mod
    from clipper.analytics.score import ScoredPost

    cfg = _kb_cfg(tmp_path, video60)
    ids = db.sync_campaigns(cfg.campaigns)
    cand = db.insert("candidates", campaign_id=ids["trailer"], source_key="file:1", media_path=str(video60), win_start=0, win_end=60)
    segs = json.dumps([{"start": 1, "end": 8, "role": "setup", "zoom": 1, "cx": .5, "cy": .5},
                       {"start": 10, "end": 18, "role": "reaction", "zoom": 1.3, "cx": .5, "cy": .5}])
    clip = db.insert("clips", campaign_id=ids["trailer"], candidate_id=cand, source_key="file:1", media_path=str(video60),
                     start=1, end=18, abs_start=1, abs_end=18, edit_style="story", hook="He got scared 😭", caption="c",
                     hashtags_json="[]", selector="t", status="rendered", render_path=str(video60), segments_json=segs)
    post = db.insert("posts", clip_id=clip, platform="youtube", status="published")
    sp = ScoredPost(post, "youtube", None, {}, 100, None, 5000, None, None, score=90.0, label="winner")
    monkeypatch.setattr(score_mod, "compute_scores", lambda db, cfg: {"youtube": [sp]})
    assert style_kb.refresh_own_refs(db, cfg) == [f"own{clip}"]
    ref = next(r for r in style_kb.load_kb(cfg)["refs"] if r["id"] == f"own{clip}")
    assert ref["source"] == "own" and ref["story"] == "setup -> reaction" and ref["views"] == 5000
    assert style_kb.refresh_own_refs(db, cfg) == []  # not added twice


# ------------------------------------------------------------------------------ approval
def _fake_story_render(job, cfg, workdir=None, progress=None, transcriber=None):
    Path(job.out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(job.out_path).write_bytes(b"\0" * 2048)


def test_approval_flow(tmp_cfg, db, video60):
    cfgm = tmp_cfg([file_campaign(video60, max_variants=1, max_clips_per_day=3)])
    w = Worker(cfgm, db, transcriber=FakeTranscriber(), scene_fn=lambda p: [], story_render_fn=_fake_story_render)
    for _ in range(20):
        if not w.tick():
            break
    clip = dict(db.one("SELECT * FROM clips"))
    assert clip["status"] == "rendered" and clip["owner_state"] == "pending"
    assert db.scalar("SELECT COUNT(*) FROM posts") == 0  # nothing queued before the owner says yes
    note = db.one("SELECT * FROM notifications WHERE kind = 'approval'")
    assert note["file_path"] == clip["render_path"] and f"appr:hl:{clip['id']}" in note["buttons_json"]
    assert "Segments" in note["text"] and clip["hook"] in note["text"]
    tg = TG()
    bot = Bot(cfgm, db, tg, OWNER)

    def press(data, uid):
        tg.updates = [{"update_id": uid, "callback_query": {"id": f"c{uid}", "data": data,
                                                            "message": {"message_id": uid, "chat": {"id": OWNER}}}}]
        bot.poll_updates(0)

    # new headline -> worker rewrites it, re-renders, asks again
    old = clip["hook"]
    press(f"appr:hl:{clip['id']}", 1)
    assert db.scalar("SELECT owner_state FROM clips") == "regen"
    for _ in range(5):
        if not w.tick():
            break
    clip = dict(db.one("SELECT * FROM clips"))
    assert clip["hook"] != old and clip["owner_state"] == "pending" and clip["status"] == "rendered"
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind = 'approval'") == 2
    press(f"appr:ok:{clip['id']}", 2)
    assert db.scalar("SELECT owner_state FROM clips") == "approved"
    assert {r["platform"] for r in db.all("SELECT platform FROM posts")} == {"youtube", "instagram", "tiktok"}
    assert "approved" in tg.answers[-1][1]
    press(f"appr:ok:{clip['id']}", 3)  # double tap: nothing queued twice
    assert db.scalar("SELECT COUNT(*) FROM posts") == 3


def test_reject_and_graduation(db, tmp_path):
    cfg = AppConfig.model_validate({"campaigns": [{"name": "c", "campaign_url": "u", "source_mode": "file",
                                                   "source": {"url": "https://x"}}]})
    ids = db.sync_campaigns(cfg.campaigns)
    camp = cfg.campaigns[0]
    cand = db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path="/x", win_start=0, win_end=30)

    def clip(state):
        return db.insert("clips", campaign_id=ids["c"], candidate_id=cand, source_key="file:1", media_path="/x", start=0,
                         end=20, abs_start=0, abs_end=20, edit_style="story", hook="h", caption="c", hashtags_json="[]",
                         selector="t", status="rendered", owner_state=state)

    c = clip("pending")
    assert approval.reject(db, c) == f"#{c} rejected"
    assert db.one("SELECT status, owner_state FROM clips WHERE id = ?", (c,))["status"] == "rejected"
    assert approval.approval_required(db, camp, ids["c"])
    for _ in range(10):
        clip("approved")
    assert not approval.approval_required(db, camp, ids["c"])  # graduated after 10 approvals
    camp.require_approval = True
    assert approval.approval_required(db, camp, ids["c"])     # explicit setting wins


# ------------------------------------------------------------------------------ misc
def test_music_guard_keeps_bed_18db_under():
    assert music_gain_db(-14, -10) == pytest.approx(-22)       # -10 LUFS music -> -32 LUFS, 18 dB under -14
    assert music_gain_db(-14, -10, under_db=6) == pytest.approx(-22)  # can't ask for less than 18 dB
    assert music_gain_db(-14, -10, under_db=24) == pytest.approx(-28)
    f = music_mix_filter("[v]", "[m]", -14, -10)
    assert "volume=-22.00dB" in f and "amix" in f and MUSIC_MIN_UNDER_DB == 18


def test_features_ref_id_and_story_length():
    row = {"platform": "youtube", "campaign": "c", "source_mode": "file", "edit_style": "story", "hook": "h",
           "caption": "c", "start": 10, "end": 70, "transcript_text": "", "selector": "x", "ref_id": "ref2",
           "segments_json": json.dumps([{"start": 10, "end": 20}, {"start": 60, "end": 70}]), "live_at": None,
           "published_at": None, "url": None, "post_id": 1, "clip_id": 1, "external_id": None, "status": "published",
           "removed_at": None}

    class Row(dict):
        def keys(self):
            return list(super().keys())

    f = features(Row(row))
    assert f["ref_id"] == "ref2" and f["clip_len"] == 20.0
