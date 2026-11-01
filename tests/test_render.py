import pytest

from clipper import media
from clipper.config import Crop, RenderCfg
from clipper.render import RenderJob, TimeMap, build_ass, build_command, render, video_kbps_cap
from clipper.transcribe import Word

from .conftest import make_video

CFG = RenderCfg(preset="ultrafast", crf=32)


def words(start, end, step=0.5):
    out, t, i = [], start, 0
    while t < end:
        out.append(Word(t, t + 0.4, f"word{i}"))
        t += step
        i += 1
    return out


@pytest.fixture(scope="module")
def landscape(media_dir):
    return make_video(media_dir / "land.mp4", duration=14, size="1280x720", loud_at=5)


@pytest.fixture(scope="module")
def noaudio(media_dir):
    return make_video(media_dir / "noaudio.mp4", duration=8, audio=False)


@pytest.mark.slow
@pytest.mark.parametrize("layout,style", [
    ("blur_fit", "standard"),
    ("center_crop", "punch_in"),
    ("split", "wait_for_it"),
    ("blur_fit", "text_theory"),
])
def test_render_layouts_and_styles(tmp_path, landscape, layout, style):
    out = tmp_path / f"{layout}-{style}.mp4"
    job = RenderJob(str(landscape), 2.0, 8.0, str(out), layout=layout, edit_style=style, hook="Wait, did that just happen?",
                    words=words(2, 8), peak_t=5.5, facecam_crop=Crop(x=0, y=0, w=0.3, h=0.3),
                    content_crop=Crop(x=0.1, y=0, w=0.8, h=1))
    info = render(job, CFG)
    assert (info.width, info.height) == (1080, 1920)
    assert abs(info.duration - 6.0) < 0.5
    assert info.has_audio


@pytest.mark.slow
def test_render_slowmo_extends_duration(tmp_path, landscape):
    out = tmp_path / "slow.mp4"
    job = RenderJob(str(landscape), 1.0, 9.0, str(out), edit_style="slowmo_detail", hook="Watch closely", peak_t=5.0,
                    words=words(1, 9))
    info = render(job, CFG)
    assert abs(info.duration - (8.0 + 1.6)) < 0.5


@pytest.mark.slow
def test_render_keep_original_audio_and_no_audio_source(tmp_path, landscape, noaudio):
    job = RenderJob(str(landscape), 0, 5, str(tmp_path / "keep.mp4"), edit_style="slowmo_detail", keep_original_audio=True)
    info = render(job, CFG)
    assert abs(info.duration - 5.0) < 0.5  # slow-mo disabled when original audio must be kept
    cmd, _ = build_command(job, CFG, "/tmp/x.ass")
    assert "loudnorm" not in " ".join(cmd)
    job2 = RenderJob(str(noaudio), 0, 5, str(tmp_path / "na.mp4"), has_audio=False)
    info2 = render(job2, CFG)
    assert info2.has_audio  # silent track added for platform compatibility


def test_loudnorm_and_threads_in_command():
    job = RenderJob("/in.mp4", 3, 13, "/out.mp4")
    cmd, tmap = build_command(job, CFG, "/tmp/subs.ass")
    s = " ".join(cmd)
    assert "loudnorm=I=-14.0" in s and "-threads 2" in s and "1080" in s
    assert tmap.out_duration == 10


def test_ass_hook_captions_and_banner():
    job = RenderJob("/in.mp4", 10, 30, "/o.mp4", edit_style="wait_for_it", hook="Wait for {it} \\ 🎉 now",
                    words=words(10, 30), peak_t=22)
    ass = build_ass(job, CFG, TimeMap(20))
    assert "Style: Hook" in ass and "WAIT FOR IT..." in ass
    hook_line = next(l for l in ass.splitlines() if ",Hook," in l)
    assert "0:00:00.00,0:00:03.00" in hook_line and "🎉" not in hook_line and "{it}" not in hook_line
    caps = [l for l in ass.splitlines() if ",Caption," in l]
    assert len(caps) == 40 and "{\\c&H0000FFFF&}WORD0" in caps[0]
    theory = build_ass(RenderJob("/i", 0, 20, "/o", edit_style="text_theory", hook="Theory"), CFG, TimeMap(20))
    assert "0:00:00.00,0:00:20.00,Hook" in theory


def test_timemap_slowmo():
    tm = TimeMap(10, (4, 6), 2.0)
    assert tm(3) == 3 and tm(5) == 6 and tm(8) == 10 and tm.out_duration == 12


def test_bitrate_cap_fits_telegram():
    kbps = video_kbps_cap(CFG, 60)
    assert (kbps + CFG.audio_bitrate_k) * 60 / 8 / 1000 < 45
