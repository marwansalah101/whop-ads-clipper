"""Worker service: download -> analyze/transcribe -> select (batched) -> gate -> render -> queue posts.

Everything runs in one loop, one heavy job at a time (whisper, ffmpeg render,
scene detection never overlap) which keeps a 2-core box responsive for capture.
"""
from __future__ import annotations

import json
import logging
import signal
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import media
from .alerts import alert
from . import proc
from .capture.file_source import (Downloader, clean_partials, config_uris, default_downloader, discover_sources,
                                  fetch_source, remove_stale_sources, slug)
from .progress import Progress
from . import approval
from .config import AppConfig, Campaign, ConfigManager
from .db import Database, dumps, loads
from .detect.scenes import detect_cuts
from .detect.variants import generate_variants, story_moments, story_target
from .gate import gate_clip
from .render import RenderJob, render
from .story import StorySegment, segments_from_json as story_from_json
from .story_render import StoryRenderJob, render_story
from .select.runner import ProviderFactory, funnel_line, make_providers, run_selection
from .heavy import configure as configure_heavy_lock
from .heavy import heavy_job
from .transcribe import (Transcriber, make_transcriber, segments_from_json, segments_to_json, slice_segments,
                         transcribe_media, words_in_range)

log = logging.getLogger(__name__)

RMS_HOP = 0.5
MAX_RENDER_ATTEMPTS = 3
TOPUP_INTERVAL_S = 24 * 3600
WINDOW_SLACK_S = 3.0


class Worker:
    def __init__(self, cfgm: ConfigManager, db: Database, transcriber: Optional[Transcriber] = None,
                 provider_factory: ProviderFactory = make_providers, downloader: Optional[Downloader] = None,
                 render_fn: Callable = render, silence_fn: Callable = media.silence_ratio,
                 scene_fn: Callable = detect_cuts, story_render_fn: Callable = render_story,
                 face_fn: Optional[Callable] = None, caption_transcriber: Optional[Transcriber] = None,
                 startup: bool = True):
        self.cfgm = cfgm
        self.db = db
        cfg = cfgm.get()
        configure_heavy_lock(cfg.data_dir)
        self.transcriber = transcriber or make_transcriber(cfg.transcribe, download_root=str(cfg.data_dir / "models"))
        self.provider_factory = provider_factory
        self.downloader = downloader or default_downloader()
        self.render_fn = render_fn
        self.story_render_fn = story_render_fn
        self.face_fn = face_fn
        self._caption_transcriber = caption_transcriber
        self.silence_fn = silence_fn
        self.scene_fn = scene_fn
        self._cfg_version = -1
        self._stop = False
        self.progress = Progress(db, "worker")
        if startup:  # CLI tools (reanalyze) reuse the analysis steps without touching the service's in-flight work
            self.recover()
            clean_partials(db, cfg)

    @property
    def cfg(self) -> AppConfig:
        return self.cfgm.get()

    # ------------------------------------------------------------------ setup
    def recover(self) -> None:
        """Reset rows left mid-flight by a crash/restart."""
        self.db.execute("UPDATE clips SET status = 'approved' WHERE status = 'rendering'")
        self.db.execute("UPDATE sources SET status = 'pending' WHERE status = 'downloading'")
        self.db.execute("UPDATE sources SET status = 'ready' WHERE status = 'analyzing'")

    def sync(self) -> dict[str, int]:
        cfg = self.cfg
        if self.cfgm.version != self._cfg_version:
            ids = self.db.sync_campaigns(cfg.campaigns)
            self._cfg_version = self.cfgm.version
            wanted = {ids[c.name]: config_uris(c) for c in cfg.campaigns if c.source_mode == "file"}
            remove_stale_sources(self.db, wanted)
            for camp in cfg.active_campaigns("file"):
                n = discover_sources(self.db, ids[camp.name], camp)
                if n:
                    log.info("campaign %s: %d new source(s)", camp.name, n)
        return {c.name: self.db.campaign_id(c.name) for c in cfg.campaigns}

    def campaign_for(self, campaign_id: int) -> Optional[Campaign]:
        name = self.db.campaign_name(campaign_id)
        camp = self.cfg.campaign(name) if name else None
        return camp if camp and camp.active else None

    # ------------------------------------------------------------------ loop
    def tick(self, now: Optional[float] = None) -> bool:
        now = now or time.time()
        self.sync()
        self.progress.beat()
        did = False
        if self.selection_due(now):
            stats = run_selection(self.db, self.cfg, self.provider_factory, now=now)
            if stats["candidates"]:
                log.info("selection: %s", stats)
            did = did or bool(stats["candidates"])
        try:
            for step in (self.step_gate, self.step_regen_headline, self.step_render, self.step_addref,
                         self.step_transcribe_live, self.step_download, self.step_analyze):
                if step(now):
                    return True
            return did
        finally:
            self.progress.idle()

    def run_forever(self, idle_sleep: float = 10.0) -> None:
        # SIGTERM: flag stop and terminate yt-dlp/ffmpeg/whisper children within seconds; the
        # interrupted item is left resumable (see recover()), so systemd never has to SIGKILL us.
        proc.install_sigterm(lambda: setattr(self, "_stop", True))
        self.progress.start()
        log.info("worker started")
        while not self._stop:
            try:
                worked = self.tick()
            except proc.Interrupted:
                log.info("work interrupted for shutdown; it resumes on next start")
                break
            except Exception as e:  # keep the service alive; record and back off
                log.exception("worker tick failed")
                self.db.log_error("worker", repr(e))
                worked = False
            if not worked:
                for _ in range(int(idle_sleep)):
                    if self._stop:
                        break
                    time.sleep(1)
        self.progress.set("stopping")
        self.progress.beat()
        self.progress.stop()
        log.info("worker stopped")

    def selection_due(self, now: float) -> bool:
        last = self.db.kv_get("select:last_batch_at", 0) or 0
        if now - float(last) < self.cfg.llm.batch_interval_min * 60:
            return False
        return bool(self.db.scalar("SELECT 1 FROM candidates WHERE status = 'ready' LIMIT 1"))

    # ------------------------------------------------------------------ steps
    def step_gate(self, now: float) -> bool:
        row = self.db.one("SELECT * FROM clips WHERE status = 'selected' ORDER BY id LIMIT 1")
        if not row:
            return False
        clip = dict(row)
        camp = self.campaign_for(clip["campaign_id"])
        if camp is None:
            self.db.update("clips", clip["id"], status="rejected", reject_reason="campaign inactive")
            return True
        res = gate_clip(self.db, self.cfg, clip, camp, silence_fn=self.silence_fn)
        if res.ok:
            self.db.update("clips", clip["id"], status="approved")
            log.info("clip %d approved", clip["id"])
        else:
            self.db.update("clips", clip["id"], status="rejected", reject_reason=res.reason)
            log.info("clip %d rejected: %s", clip["id"], res.reason)
        log.info("funnel %s", funnel_line(self.db, clip["source_key"]))
        return True

    def step_render(self, now: float) -> bool:
        row = self.db.one("SELECT * FROM clips WHERE status = 'approved' ORDER BY id LIMIT 1")
        if not row:
            return False
        clip = dict(row)
        camp = self.campaign_for(clip["campaign_id"])
        if camp is None:
            self.db.update("clips", clip["id"], status="rejected", reject_reason="campaign inactive")
            return True
        cand = self.db.one("SELECT * FROM candidates WHERE id = ?", (clip["candidate_id"],))
        segs = segments_from_json(cand["transcript_json"]) if cand else []
        out = self.cfg.data_dir / "renders" / slug(camp.name) / f"clip{clip['id']}.mp4"
        layout = camp.effective_layout()
        self.db.update("clips", clip["id"], status="rendering", render_attempts=clip["render_attempts"] + 1)
        self.progress.set("render", 0, f"clip {clip['id']} ({camp.name})")
        try:
            if layout == "headline":
                self._render_story(clip, camp, out)
            else:
                job = RenderJob(
                    media_path=clip["media_path"], start=clip["start"], end=clip["end"], out_path=str(out),
                    layout=layout, edit_style=clip["edit_style"], hook=clip["hook"],
                    words=words_in_range(segs, clip["start"], clip["end"]),
                    peak_t=cand["peak_t"] if cand else None,
                    facecam_crop=camp.facecam_crop, content_crop=camp.content_crop,
                    keep_original_audio=camp.rules.keep_original_audio,
                    has_audio=media.has_audio(clip["media_path"]),
                )
                self._render(job)
        except proc.Interrupted:
            self.db.update("clips", clip["id"], status="approved", render_attempts=clip["render_attempts"])
            raise
        except Exception as e:
            attempts = clip["render_attempts"] + 1
            failed = attempts >= MAX_RENDER_ATTEMPTS
            self.db.update("clips", clip["id"], status="failed" if failed else "approved", reject_reason=str(e)[:500])
            self.db.log_error("render", f"clip {clip['id']}: {e}")
            log.error("render clip %d failed (%d/%d): %s", clip["id"], attempts, MAX_RENDER_ATTEMPTS, e)
            if failed:
                alert(self.db, f"render_failed:{clip['id']}", f"Render failed 3x for clip {clip['id']} ({camp.name}): {str(e)[:300]}",
                      self.cfg.ops.alert_cooldown_h)
            return True
        needs_ok = clip.get("owner_state") == "rerender" or approval.approval_required(self.db, camp, clip["campaign_id"])
        with self.db.tx():
            self.db.update("clips", clip["id"], status="rendered", render_path=str(out), rendered_at=time.time(),
                           render_style=approval.render_style(self.cfg, camp))
            if not needs_ok:
                approval.queue_posts(self.db, self.cfg, clip["id"], camp)
        log.info("funnel %s", funnel_line(self.db, clip["source_key"]))
        if needs_ok:
            approval.request_approval(self.db, dict(self.db.one("SELECT * FROM clips WHERE id = ?", (clip["id"],))), camp)
            log.info("clip %d rendered -> %s (waiting for owner approval)", clip["id"], out)
        else:
            log.info("clip %d rendered -> %s", clip["id"], out)
        return True

    def step_regen_headline(self, now: float) -> bool:
        """Owner tapped "New headline": write a different one, re-render, ask again."""
        row = self.db.one("SELECT * FROM clips WHERE owner_state = 'regen' AND status = 'rendered' ORDER BY id LIMIT 1")
        if not row:
            return False
        clip = dict(row)
        camp = self.campaign_for(clip["campaign_id"])
        if camp is None:
            self.db.update("clips", clip["id"], status="rejected", reject_reason="campaign inactive", owner_state=None)
            return True
        cand = self.db.one("SELECT streamer FROM candidates WHERE id = ?", (clip["candidate_id"],))
        self.progress.set("headline", None, f"clip {clip['id']}")
        try:
            providers = list(self.provider_factory(self.cfg) or [])
        except Exception as e:
            log.warning("no LLM providers for the new headline: %s", e)
            providers = []
        if not isinstance(providers, list):
            providers = [providers]
        hook, source = approval.new_headline(clip, camp, self.cfg, providers, cand["streamer"] if cand else None)
        self.db.update("clips", clip["id"], hook=hook, status="approved", owner_state="rerender", render_attempts=0,
                       selector=f"{clip['selector']}+headline/{source}")
        log.info("clip %d: new headline via %s: %r", clip["id"], source, hook)
        return True

    def step_addref(self, now: float) -> bool:
        """Videos sent to the bot with /addref wait in data/refs/inbox; draft a style ref for each."""
        from . import style_kb

        job = style_kb.next_inbox_job(self.cfg)
        if job is None:
            return False
        self.progress.set("addref", None, job.name)
        try:
            style_kb.process_inbox_job(self.db, self.cfg, job)
        except proc.Interrupted:
            raise
        except Exception as e:
            log.exception("addref job %s failed", job.name)
            self.db.notify("info", f"⚠️ /addref failed for {job.name}: {str(e)[:300]}")
            style_kb.finish_inbox_job(job, ok=False)
        return True

    def story_segments(self, clip: dict) -> list[StorySegment]:
        segs = story_from_json(clip.get("segments_json"))
        return segs or [StorySegment(clip["start"], clip["end"], "action")]  # clips selected before story editing

    def caption_transcriber(self) -> Transcriber:
        """Word captions come from transcribing the FINAL clip audio with a better model (small.en)."""
        if self._caption_transcriber is None:
            tc = self.cfg.transcribe.model_copy(update={"model": self.cfg.render.captions_model, "vad_filter": True})
            self._caption_transcriber = make_transcriber(tc, download_root=str(self.cfg.data_dir / "models"))
        return self._caption_transcriber

    def _render_story(self, clip: dict, camp: Campaign, out: Path) -> None:
        cfg = self.cfg
        info = media.probe(clip["media_path"])
        segs = self.story_segments(clip)
        reactions = [s for s in segs if s.role == "reaction" and s.zoom > 1.0]
        if reactions:
            from . import faces

            model = faces.model_path(cfg.data_dir, cfg.render.face_model)
            find = self.face_fn or (lambda path, t: faces.face_center(path, t, model))
            with heavy_job("faces"):
                for s in reactions:
                    c = find(clip["media_path"], (s.start + s.end) / 2)
                    if c:
                        s.cx, s.cy = c
        job = StoryRenderJob(
            media_path=clip["media_path"], segments=segs, headline=clip["hook"], out_path=str(out),
            keep_original_audio=camp.rules.keep_original_audio, has_audio=info.has_audio,
            src_w=info.width or 1920, src_h=info.height or 1080, src_fps=info.fps or float(cfg.render.fps),
            captions=[] if camp.captions == "words" else None,
            font_dirs=(cfg.data_dir / "fonts",), headline_cfg=cfg.headline,
        )
        transcriber = self.caption_transcriber() if camp.captions == "words" else None
        self.story_render_fn(job, cfg.render, workdir=str(self.tmp_dir()), transcriber=transcriber,
                             progress=lambda pct: self.progress.set("render", pct, self.progress.detail))

    def _render(self, job) -> None:
        try:
            self.render_fn(job, self.cfg.render, workdir=str(self.tmp_dir()),
                           progress=lambda pct: self.progress.set("render", pct, self.progress.detail))
        except TypeError as e:
            if "progress" not in str(e):
                raise
            self.render_fn(job, self.cfg.render, workdir=str(self.tmp_dir()))

    def step_transcribe_live(self, now: float) -> bool:
        row = self.db.one("SELECT * FROM candidates WHERE status = 'new' ORDER BY id LIMIT 1")
        if not row:
            return False
        if not Path(row["media_path"]).is_file():
            self.db.update("candidates", row["id"], status="error", error="media missing")
            return True
        self.progress.set("transcribe", None, f"candidate {row['id']}")
        try:
            segs = transcribe_media(self.transcriber, row["media_path"], workdir=str(self.tmp_dir()),
                                    chunk_s=self.cfg.transcribe.chunk_s)
        except Exception as e:
            self.db.update("candidates", row["id"], status="error", error=str(e)[:500])
            self.db.log_error("transcribe", f"candidate {row['id']}: {e}")
            log.error("transcription failed for candidate %d: %s", row["id"], e)
            return True
        self.db.update("candidates", row["id"], status="ready", transcript_json=segments_to_json(segs))
        log.info("candidate %d transcribed (%d segments)", row["id"], len(segs))
        return True

    def step_download(self, now: float) -> bool:
        row = self.db.one(
            "SELECT s.* FROM sources s JOIN campaigns c ON c.id = s.campaign_id "
            "WHERE s.status = 'pending' AND c.active = 1 ORDER BY s.id LIMIT 1"
        )
        if not row:
            return False
        self.progress.set("download", 0, f"source {row['id']}: {row['uri'][:80]}")
        fetch_source(self.db, self.cfg, dict(row), self.downloader,
                     progress=lambda pct: self.progress.set("download", pct, self.progress.detail))
        return True

    def step_analyze(self, now: float) -> bool:
        row = self.db.one(
            "SELECT s.* FROM sources s JOIN campaigns c ON c.id = s.campaign_id "
            "WHERE s.status = 'ready' AND c.active = 1 ORDER BY s.id LIMIT 1"
        )
        if row:
            self.analyze_source(dict(row), now)
            return True
        # periodic top-up of variants for analysed sources still under max_variants
        for row in self.db.all(
            "SELECT s.* FROM sources s JOIN campaigns c ON c.id = s.campaign_id WHERE s.status = 'analyzed' AND c.active = 1"
        ):
            last = self.db.kv_get(f"topup:{row['id']}", 0) or 0
            if now - float(last) >= TOPUP_INTERVAL_S:
                self.db.kv_set(f"topup:{row['id']}", now)
                if self.make_variants(dict(row)):
                    return True
        return False

    # ------------------------------------------------------------------ file analysis
    def analysis_path(self, src_id: int) -> Path:
        return self.cfg.data_dir / "sources" / "analysis" / f"src{src_id}.json"

    def analyze_source(self, src: dict, now: float, candidate_status: str = "ready") -> None:
        self.db.update("sources", src["id"], status="analyzing")
        path = src["local_path"]
        try:
            ap = self.analysis_path(src["id"])
            ap.parent.mkdir(parents=True, exist_ok=True)
            log.info("analyzing source %d (%s)", src["id"], path)
            with heavy_job("analyze"):
                self.progress.set("analyze", 5, f"source {src['id']}: transcribing")
                segs = (transcribe_media(self.transcriber, path, workdir=str(self.tmp_dir()), chunk_s=self.cfg.transcribe.chunk_s)
                        if media.has_audio(path) else [])
                self.progress.set("analyze", 60, f"source {src['id']}: scene detection")
                try:
                    cuts = self.scene_fn(path, progress=lambda pct: self.progress.set("analyze", 60 + 0.35 * pct,
                                                                                       self.progress.detail))
                except TypeError:
                    cuts = self.scene_fn(path)
                self.progress.set("analyze", 95, f"source {src['id']}: variants")
            ap.write_text(json.dumps({"cuts": cuts, "transcript": json.loads(segments_to_json(segs))}))
            self.db.update("sources", src["id"], status="analyzed", transcript_path=str(ap), error=None)
        except Exception as e:
            self.db.update("sources", src["id"], status="error", error=str(e)[:1000])
            self.db.log_error("analyze", f"source {src['id']}: {e}")
            alert(self.db, f"analyze_failed:{src['id']}", f"Analysis failed for source {src['id']}: {str(e)[:300]}",
                  self.cfg.ops.alert_cooldown_h)
            log.exception("analysis of source %d failed", src["id"])
            return
        self.db.kv_set(f"topup:{src['id']}", now)
        self.make_variants(self.db.one("SELECT * FROM sources WHERE id = ?", (src["id"],)), status=candidate_status)

    def make_variants(self, src: dict, status: str = "ready") -> int:
        camp = self.campaign_for(src["campaign_id"])
        if camp is None or not src["transcript_path"] or not Path(src["transcript_path"]).is_file():
            return 0
        data = json.loads(Path(src["transcript_path"]).read_text())
        segs = segments_from_json(json.dumps(data["transcript"]))
        cuts = data.get("cuts", [])
        source_key = f"file:{src['id']}"
        existing_live = self.db.all(
            "SELECT signals_json, edit_style, status, peak_t FROM candidates WHERE source_key = ? AND status != 'superseded'",
            (source_key,)
        )
        taken, active = [], 0
        for r in existing_live:
            sig = loads(r["signals_json"], {})
            if "var_start" in sig:
                taken.append((sig["var_start"], sig["var_end"], r["edit_style"]))
            if r["status"] in ("new", "ready", "hold"):
                active += 1
        active += int(self.db.scalar(
            "SELECT COUNT(*) FROM clips WHERE source_key = ? AND status NOT IN ('rejected', 'failed')", (source_key,)
        ) or 0)
        story = camp.effective_layout() == "headline"
        target = (story_target(src["duration"] or 0.0, camp.max_variants, camp.candidate_every_min) if story
                  else camp.max_variants)
        budget = target - active
        if budget <= 0:
            return 0
        rms = media.rms_series(src["local_path"], hop_s=RMS_HOP) if media.has_audio(src["local_path"]) else np.zeros(0)
        # max_variants applies to non-rejected output; `taken` only prevents re-proposing the same ranges
        styles, preferred_len = camp.styles(), None
        try:
            from .analytics.adapt import Adapter

            ad = Adapter.cached(self.db, self.cfg)
            if ad.active:  # learned order/length, always within the campaign's allowed styles and min/max length
                styles = ad.style_order(camp.styles(), context=f"{camp.name}/source {src['id']}")
                preferred_len = ad.length_target(camp.rules, context=camp.name)
        except Exception:
            log.exception("adaptation unavailable; using defaults")
        if story:
            # story candidates: one per moment (peaks >= 60 s apart, ~1 per candidate_every_min across the
            # whole source), window up to 3 min.  Moments already taken (incl. kept clips) are not re-proposed.
            peaks = [loads(r["signals_json"], {}).get("moment_peak", r["peak_t"]) for r in existing_live]
            variants = story_moments(src["duration"], rms, RMS_HOP, cuts, segs, budget,
                                     existing_peaks=[p for p in peaks if p is not None],
                                     bucket_s=camp.candidate_every_min * 60.0)
        else:
            variants = generate_variants(src["duration"], rms, RMS_HOP, cuts, segs, camp.rules, styles,
                                         max_variants=budget + len(taken), gate=self.cfg.gate, existing=taken,
                                         preferred_len=preferred_len)
        variants = variants[:budget]
        for v in variants:
            slack = 0.0 if v.style == "story" else WINDOW_SLACK_S
            w0 = max(0.0, v.start - slack)
            w1 = min(src["duration"], v.end + slack)
            self.db.insert(
                "candidates", campaign_id=src["campaign_id"], source_id=src["id"], source_key=source_key,
                media_path=src["local_path"], media_offset=0.0, win_start=w0, win_end=w1, peak_t=v.peak,
                score=v.score, edit_style=v.style,
                signals_json=dumps({**v.signals, "var_start": v.start, "var_end": v.end}),
                transcript_json=segments_to_json(slice_segments(segs, w0, w1)), status=status,
            )
        if variants:
            log.info("source %d (%.0f min): %d new candidates (target %d, %d already active)", src["id"],
                     (src["duration"] or 0) / 60, len(variants), target, active)
            log.info("funnel %s", funnel_line(self.db, source_key))
        return len(variants)

    def tmp_dir(self) -> Path:
        p = self.cfg.data_dir / "tmp"
        p.mkdir(parents=True, exist_ok=True)
        return p
