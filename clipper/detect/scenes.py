"""Scene-cut detection with PySceneDetect (ffmpeg scene filter fallback)."""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def detect_cuts(path: str | Path, threshold: float = 27.0, frame_skip: int = 1, progress=None) -> list[float]:
    """Return scene-cut times in seconds (excluding t=0)."""
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
    except ImportError:  # pragma: no cover - exercised only without scenedetect
        log.warning("PySceneDetect unavailable, using ffmpeg scene filter")
        return detect_cuts_ffmpeg(path)
    try:
        from ..proc import Interrupted, check_shutdown

        video = open_video(str(path))
        total = max(1.0, float(video.duration.get_seconds()) if video.duration else 1.0)
        sm = SceneManager()
        sm.auto_downscale = True
        sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=15))

        def cb(frame, tc):  # called per processed frame: honour shutdown, report progress
            check_shutdown()
            if progress is not None:
                progress(100.0 * tc.get_seconds() / total)

        sm.detect_scenes(video=video, frame_skip=frame_skip, show_progress=False, callback=cb)
        scenes = sm.get_scene_list()
    except Interrupted:
        raise
    except Exception as e:  # opencv decode issues on odd containers
        log.warning("PySceneDetect failed (%s), using ffmpeg scene filter", e)
        return detect_cuts_ffmpeg(path)
    return [float(start.get_seconds()) for start, _end in scenes[1:]]


_PTS = re.compile(r"pts_time:([\d.]+)")


def detect_cuts_ffmpeg(path: str | Path, threshold: float = 0.35, timeout: float = 7200) -> list[float]:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-an", "-vf",
           f"scale=320:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    from ..proc import run

    res = run(cmd, timeout=timeout)
    return [float(x) for x in _PTS.findall(res.stderr.decode("utf-8", "replace"))]
