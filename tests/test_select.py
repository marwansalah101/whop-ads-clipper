import json

import pytest

from clipper.config import AppConfig
from clipper.db import dumps
from clipper.errors import SelectionError
from clipper.select.base import (BatchOutput, CampaignBrief, CandidateInfo, LLMProvider, build_prompt, parse_output,
                                 validate_decisions)
from clipper.select.heuristic import heuristic_decisions
from clipper.select.runner import llm_select, run_selection
from clipper.transcribe import Segment, Word, segments_to_json


def brief(**kw):
    b = dict(name="c", min_s=10, max_s=20, required_tags=["#Tag"], required_text=["@brand"], banned_words=["damn"],
             remaining_today=2)
    b.update(kw)
    return CampaignBrief(**b)


def cand(i, score=1.0, style="standard", mode="file", ws=0.0, we=40.0):
    return CandidateInfo(id=i, campaign="c", source_mode=mode, edit_style=style, win_start=ws, win_end=we,
                         peak_t=(ws + we) / 2, score=score, transcript="[1.0] What a moment this is! [3.0] It was wild.")


def good(cid, start=5, end=20):
    return {"candidate_id": cid, "keep": True, "start": start, "end": end, "hook": "You will not believe this",
            "caption": "Huge moment. @brand", "hashtags": ["#Tag", "fyp"]}


def test_heuristic_obeys_rules_and_quota():
    cands = [cand(1, 0.5), cand(2, 3.0), cand(3, 2.0, style="wait_for_it")]
    ds = heuristic_decisions(cands, {"c": brief()})
    kept = [d for d in ds if d.keep]
    assert [d.candidate_id for d in kept] == [2, 3]  # top-2 by score
    for d in kept:
        assert 10 <= d.end - d.start <= 20
        assert len(d.hook.split()) <= 8
        assert "#Tag" in d.hashtags and "@brand" in d.caption
    out = BatchOutput(decisions=ds)
    validate_decisions(out, cands, {"c": brief()})  # heuristic output passes the same validator


def test_validate_catches_everything():
    cands = [cand(1), cand(2)]
    bad = {"decisions": [
        {**good(1), "hook": "one two three four five six seven eight nine"},
        {**good(2), "start": 0, "end": 45, "hashtags": ["#other"], "caption": "no brand damn"},
    ]}
    with pytest.raises(SelectionError) as e:
        validate_decisions(BatchOutput.model_validate(bad), cands, {"c": brief()})
    msg = str(e.value)
    for frag in ("hook has 9 words", "outside window", "length", "banned word"):
        assert frag in msg
    # required tags / required text are appended by code instead of failing the candidate
    out = BatchOutput.model_validate({"decisions": [{**good(1), "hashtags": ["#other"], "caption": "Big one."}]})
    d = validate_decisions(out, [cand(1)], {"c": brief()})[0]
    assert d.hashtags[0] == "#Tag" and d.caption.endswith("@brand")


def test_validate_normalises_and_drops_missing():
    out = BatchOutput.model_validate({"decisions": [good(1)]})
    ds = validate_decisions(out, [cand(1), cand(2)], {"c": brief()})
    assert ds[0].hashtags == ["#Tag", "#fyp"]
    assert ds[1].candidate_id == 2 and not ds[1].keep


def test_parse_output_handles_fences_and_garbage():
    raw = "```json\n" + json.dumps({"decisions": [good(1)]}) + "\n```"
    assert parse_output(raw).decisions[0].candidate_id == 1
    assert parse_output("Sure! " + json.dumps({"decisions": []}) + " done").decisions == []
    with pytest.raises(SelectionError):
        parse_output("no json here")
    with pytest.raises(SelectionError):
        parse_output(json.dumps({"decisions": [{"candidate_id": 1}]}))


def test_prompt_contains_rules_and_feedback():
    p = build_prompt([cand(7)], {"c": brief()}, error_feedback="bad hook")
    assert '"candidate_id": 7' in p and "#Tag" in p and "bad hook" in p and "remaining_today" in p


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


def test_llm_retry_once_then_success():
    p = FakeProvider(["not json", json.dumps({"decisions": [good(1)]})])
    ds = llm_select(p, [cand(1)], {"c": brief()})
    assert ds[0].keep and len(p.prompts) == 2
    assert "REJECTED" in p.prompts[1]


def test_llm_two_failures_raise():
    p = FakeProvider([RuntimeError("boom"), "nope"])
    with pytest.raises(SelectionError):
        llm_select(p, [cand(1)], {"c": brief()})


def _seed(db, cfg):
    ids = db.sync_campaigns(cfg.campaigns)
    segs = [Segment(0, 30, "What a moment! It was wild and everyone loved it.",
                    [Word(i, i + 0.5, f"word{i}") for i in range(30)])]
    for i in range(3):
        db.insert("candidates", campaign_id=ids["c"], source_key="file:1", media_path="/x.mp4", win_start=0,
                  win_end=30, peak_t=15, score=float(i), transcript_json=segments_to_json(segs), status="ready")
    return ids


def _cfg(provider="codex_exec"):
    return AppConfig.model_validate({"llm": {"chain": [provider]}, "campaigns": [{
        "name": "c", "campaign_url": "https://whop.com/c", "source_mode": "file", "source": {"url": "https://x/a.mp4"},
        "rules": {"min_s": 10, "max_s": 20, "required_tags": ["#Tag"]}, "max_clips_per_day": 2}]})


def test_run_selection_falls_back_to_heuristic_and_alerts(db):
    cfg = _cfg()
    _seed(db, cfg)
    prov = FakeProvider(["garbage", "still garbage"])
    stats = run_selection(db, cfg, provider_factory=lambda c: prov, now=1_700_000_000)
    assert stats["selector"] == "heuristic-fallback"
    assert stats["kept"] == 2 and stats["dropped"] == 0 and stats["deferred"] == 1  # over quota: waits, not dropped
    assert db.scalar("SELECT COUNT(*) FROM candidates WHERE status = 'ready'") == 1
    assert db.scalar("SELECT COUNT(*) FROM notifications WHERE kind='alert'") == 1
    clip = db.one("SELECT * FROM clips ORDER BY id LIMIT 1")
    assert clip["word_count"] > 0 and json.loads(clip["hashtags_json"])[0] == "#Tag"


def test_run_selection_with_llm(db):
    cfg = _cfg()
    _seed(db, cfg)
    ids = [r["id"] for r in db.all("SELECT id FROM candidates ORDER BY id")]
    resp = {"decisions": [{**good(ids[0], 2, 14), "caption": "Big one."}, {"candidate_id": ids[1], "keep": False,
            "start": None, "end": None, "hook": "", "caption": "", "hashtags": []}]}
    cfg.campaigns[0].rules.required_text = []
    prov = FakeProvider([json.dumps(resp)])
    stats = run_selection(db, cfg, provider_factory=lambda c: prov)
    assert {k: stats[k] for k in ("candidates", "kept", "dropped", "deferred", "selector")} == \
        {"candidates": 3, "kept": 1, "dropped": 2, "deferred": 0, "selector": "fake"}
    clip = db.one("SELECT * FROM clips")
    assert (clip["start"], clip["end"], clip["selector"]) == (2, 14, "fake")


def test_run_selection_respects_daily_quota(db):
    cfg = _cfg("heuristic")
    ids = _seed(db, cfg)
    for _ in range(2):
        db.insert("clips", campaign_id=ids["c"], candidate_id=db.scalar("SELECT MIN(id) FROM candidates"), source_key="x", media_path="/x", start=0, end=10,
                  abs_start=0, abs_end=10, edit_style="standard", hook="h", caption="c", hashtags_json=dumps([]),
                  selector="t", status="rendered")
    stats = run_selection(db, cfg)
    assert stats["candidates"] == 0
    assert db.scalar("SELECT COUNT(*) FROM candidates WHERE status='ready'") == 3


from clipper.select.anthropic_api import AnthropicProvider
from clipper.select.codex_exec import CodexExecProvider
from clipper.select.runner import make_providers


def test_default_chain_is_codex_then_heuristic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    cfg = AppConfig()
    assert cfg.llm.chain == ["codex_exec", "heuristic"]
    assert [type(p) for p in make_providers(cfg)] == [CodexExecProvider]


def test_anthropic_needs_chain_enabled_and_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    listed = {"chain": ["codex_exec", "anthropic_api"]}
    assert len(make_providers(AppConfig.model_validate({"llm": listed}))) == 1  # listed but not enabled
    enabled = {**listed, "anthropic": {"enabled": True}}
    assert len(make_providers(AppConfig.model_validate({"llm": enabled}))) == 1  # enabled but no key
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    provs = make_providers(AppConfig.model_validate({"llm": enabled}))
    assert [type(p) for p in provs] == [CodexExecProvider, AnthropicProvider]
    assert AppConfig.model_validate({"llm": enabled}).llm.chain[-1] == "heuristic"
    # enabled + key but not listed in the chain: still unused
    assert len(make_providers(AppConfig.model_validate({"llm": {"anthropic": {"enabled": True}}}))) == 1


def test_legacy_provider_key_and_chain_normalisation():
    assert AppConfig.model_validate({"llm": {"provider": "heuristic"}}).llm.chain == ["heuristic"]
    assert AppConfig.model_validate({"llm": {"provider": "codex_exec"}}).llm.chain == ["codex_exec", "heuristic"]
    assert AppConfig.model_validate({"llm": {"chain": ["heuristic", "codex_exec"]}}).llm.chain == ["heuristic"]


def test_chain_falls_through_to_next_provider(db):
    cfg = _cfg()
    cfg.campaigns[0].rules.required_text = []
    _seed(db, cfg)
    ids = [r["id"] for r in db.all("SELECT id FROM candidates ORDER BY id")]
    first = FakeProvider(["junk", "junk"])
    first.name = "codex_exec"
    second = FakeProvider([json.dumps({"decisions": [{**good(ids[0], 2, 14), "caption": "Ok."}]})])
    second.name = "anthropic_api"
    stats = run_selection(db, cfg, provider_factory=lambda c: [first, second])
    assert stats["selector"] == "anthropic_api" and stats["kept"] == 1
    assert "codex_exec" in db.one("SELECT text FROM notifications WHERE kind='alert'")["text"]
