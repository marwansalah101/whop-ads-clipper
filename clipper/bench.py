"""``python -m clipper bench``: time each heavy stage and report its peak RSS.

Every stage runs in a fresh Python process so its numbers are its own:
  peak = stage process RSS + largest child it spawned (ffmpeg / whisper job), which is what the
  worker's cgroup actually has to hold at that moment.  Stages take the heavy-job lock, so a
  running worker and the benchmark never overlap.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

DEFAULT_LIMIT_MB = 1400.0  # matches MemoryMax=1400M of clipper-worker.service
STAGES = ("idle", "scenes", "whisper", "render")


def make_source(path: Path, seconds: int, size: str = "1920x1080") -> Path:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate=30:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=frequency=300:duration={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


def _stage_main(argv: list[str]) -> int:
    """Child entry point: run one stage, write timing + peaks as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--config", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--engine", default="faster_whisper")
    p.add_argument("--render-seconds", type=float, default=45.0)
    a = p.parse_args(argv)

    from .config import load_config
    from .heavy import children_peak_mb, configure, self_peak_mb

    cfg = load_config(a.config)
    configure(cfg.data_dir)
    t0 = time.monotonic()
    extra = 0.0
    if a.stage == "idle":
        import clipper.worker  # noqa: F401  (the worker's resident footprint)
    elif a.stage == "scenes":
        from .detect.scenes import detect_cuts
        from .heavy import heavy_job

        with heavy_job("bench-scenes"):
            detect_cuts(a.src)
    elif a.stage == "whisper":
        from .transcribe import SubprocessWhisperTranscriber, transcribe_media

        tr = SubprocessWhisperTranscriber(cfg.transcribe, download_root=str(cfg.data_dir / "models"), engine=a.engine)
        transcribe_media(tr, a.src, chunk_s=cfg.transcribe.chunk_s)
        extra = tr.last_peak_mb or 0.0
    elif a.stage == "render":
        from .render import RenderJob, render
        from .transcribe import Word

        words = [Word(i * 0.4, i * 0.4 + 0.3, f"word{i}") for i in range(int(a.render_seconds / 0.4))]
        with tempfile.TemporaryDirectory() as td:
            render(RenderJob(a.src, 0.0, a.render_seconds, str(Path(td) / "bench.mp4"), layout="blur_fit",
                             edit_style="punch_in", hook="Benchmark hook text", words=words, peak_t=a.render_seconds / 2),
                   cfg.render, workdir=td)
    Path(a.out).write_text(json.dumps({
        "seconds": time.monotonic() - t0,
        "self_mb": self_peak_mb(),
        "child_mb": max(children_peak_mb(), extra),
    }))
    return 0


def meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                out[k] = float(v.split()[0]) / 1024.0
    except OSError:
        pass
    return out


def run_bench(config: str, seconds: int = 60, render_seconds: float = 45.0, skip_whisper: bool = False,
              limit_mb: float = DEFAULT_LIMIT_MB, engine: str = "faster_whisper", printer=print) -> dict:
    results: dict[str, dict] = {}
    mi = meminfo()
    if mi:
        printer(f"host: RAM {mi.get('MemTotal', 0):.0f} MB (available {mi.get('MemAvailable', 0):.0f} MB), "
                f"swap {mi.get('SwapTotal', 0):.0f} MB")
    env = dict(os.environ)
    pkg_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.TemporaryDirectory(prefix="clipper-bench-") as td:
        src = make_source(Path(td) / "bench.mp4", seconds)
        stages = [s for s in STAGES if not (skip_whisper and s == "whisper")]
        for stage in stages:
            out = Path(td) / f"{stage}.json"
            cmd = [sys.executable, "-m", "clipper.bench", "--stage", stage, "--config", str(config), "--src", str(src),
                   "--out", str(out), "--engine", engine, "--render-seconds", str(min(render_seconds, seconds))]
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            _pid, status, _ru = os.wait4(proc.pid, 0)  # (wait4's maxrss also folds in grandchildren)
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            if status != 0 or not out.is_file():
                printer(f"{stage:<8} FAILED: {err.strip()[-400:]}")
                results[stage] = {"ok": False, "error": err[-400:]}
                continue
            r = json.loads(out.read_text())
            self_mb = r["self_mb"]
            peak = self_mb + r["child_mb"]
            results[stage] = {"ok": True, "seconds": r["seconds"], "self_mb": self_mb, "child_mb": r["child_mb"], "peak_mb": peak}
    printer(f"{'stage':<8} {'time':>8} {'python':>9} {'child':>9} {'peak RSS':>10}")
    worst = 0.0
    for stage, r in results.items():
        if not r.get("ok"):
            continue
        worst = max(worst, r["peak_mb"])
        label = {"scenes": f"scenes ({seconds}s 1080p)", "whisper": f"whisper ({seconds}s)",
                 "render": f"render ({min(render_seconds, seconds):.0f}s)"}.get(stage, stage)
        printer(f"{stage:<8} {r['seconds']:>7.1f}s {r['self_mb']:>7.0f}MB {r['child_mb']:>7.0f}MB {r['peak_mb']:>8.0f}MB   {label}")
    over = [s for s, r in results.items() if r.get("ok") and r["peak_mb"] > limit_mb]
    for s in over:
        printer(f"WARNING: {s} peaked at {results[s]['peak_mb']:.0f} MB > {limit_mb:.0f} MB (worker MemoryMax); "
                f"it would swap or be OOM-killed. Lower render.threads / transcribe.chunk_s or raise MemoryMax.")
    if not over:
        printer(f"OK: worst stage {worst:.0f} MB <= {limit_mb:.0f} MB limit (stages never run concurrently)")
    return {"stages": results, "over_limit": over, "limit_mb": limit_mb}


if __name__ == "__main__":
    sys.exit(_stage_main(sys.argv[1:]))
