import os
import time
from pathlib import Path

import pytest
import yaml

from clipper.config import ConfigError, ConfigManager, load_config

ROOT = Path(__file__).resolve().parent.parent


def test_example_config_is_valid():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.owner.tz == "Africa/Cairo"
    assert cfg.posting.windows == ["11:00-14:00", "18:00-23:00"]
    assert {c.source_mode for c in cfg.campaigns} == {"file", "live_twitch"}
    live = cfg.campaign("example-streamer")
    assert live.effective_layout() == "headline"  # auto = headline style
    assert live.twitch_source.streamers == ["some_streamer"]
    trailer = cfg.campaign("example-trailer")
    assert "slowmo_detail" not in trailer.styles()  # keep_original_audio removes slow-mo
    assert trailer.rules.required_tags == ["#ExampleMovie"]


def _write(p, data):
    p.write_text(yaml.safe_dump(data))


def _camp(**kw):
    c = {"name": "a", "campaign_url": "u", "source_mode": "file", "source": {"url": "https://x/y.mp4"}}
    c.update(kw)
    return c


@pytest.mark.parametrize("bad", [
    _camp(source={}),
    _camp(source={"url": "x", "path": "y"}),
    _camp(source_mode="live_twitch", source={"streamers": []}),
    _camp(source_mode="live_twitch", source={"streamers": ["a", "b", "c"]}),
    _camp(rules={"min_s": 50, "max_s": 10}),
    _camp(facecam_crop={"x": 0.8, "y": 0, "w": 0.5, "h": 0.2}),
    _camp(allowed_platforms=["kick"]),
    _camp(rate_per_1k={"kick": 1}),
    _camp(edit_styles=["fancy"]),
    _camp(min_payout=10, max_payout=5),
])
def test_invalid_campaigns_rejected(tmp_path, bad):
    p = tmp_path / "c.yaml"
    _write(p, {"campaigns": [bad]})
    with pytest.raises(ConfigError):
        load_config(p)


def test_duplicate_names_and_bad_windows(tmp_path):
    p = tmp_path / "c.yaml"
    _write(p, {"campaigns": [_camp(), _camp()]})
    with pytest.raises(ConfigError):
        load_config(p)
    _write(p, {"posting": {"windows": ["25:00-26:00"]}})
    with pytest.raises(ConfigError):
        load_config(p)


def test_required_tags_normalised(tmp_path):
    p = tmp_path / "c.yaml"
    _write(p, {"campaigns": [_camp(rules={"required_tags": ["Movie", "#Two"], "required_text": "@brand"})]})
    cfg = load_config(p)
    assert cfg.campaigns[0].rules.required_tags == ["#Movie", "#Two"]
    assert cfg.campaigns[0].rules.required_text == ["@brand"]


def test_hot_reload_keeps_previous_on_error(tmp_path):
    p = tmp_path / "c.yaml"
    _write(p, {"campaigns": [_camp(name="one")]})
    m = ConfigManager(p, check_every_s=0)
    assert m.get().campaigns[0].name == "one"
    _write(p, {"campaigns": [_camp(name="two")]})
    os.utime(p, (time.time() + 5, time.time() + 5))
    assert m.get().campaigns[0].name == "two"
    assert m.version == 2
    p.write_text("campaigns: [ {name: broken")
    os.utime(p, (time.time() + 10, time.time() + 10))
    assert m.get().campaigns[0].name == "two"
    assert m.last_error


def test_paths_resolved_relative_to_config(tmp_path):
    p = tmp_path / "c.yaml"
    _write(p, {})
    cfg = load_config(p)
    assert Path(cfg.paths.data_dir) == (tmp_path / "data").resolve()
