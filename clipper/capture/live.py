"""Live Twitch capture service: Helix polling, recording, chat spikes -> candidate windows."""
from __future__ import annotations

import logging
import signal
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from .. import media
from ..alerts import alert, clear_alert
from ..config import AppConfig, ConfigManager
from ..story import intensity_string
from ..db import Database, dumps
from ..detect.spikes import Spike, SpikeDetector
from ..errors import AuthError, TransientError
from .buffer import SegmentBuffer, SegmentRecorder
from .chat import TwitchChat
from .twitch import HelixClient, StreamlinkLiveChecker, has_helix_keys

log = logging.getLogger(__name__)

EXIT_CONFIG = 2
MAX_RESTART_BACKOFF_S = 300.0


class StreamerMonitor:
    def __init__(self, login: str, cfg: AppConfig, db: Database,
                 recorder_factory: Callable[[str, Path], SegmentRecorder],
                 chat_factory: Callable[[str], TwitchChat],
                 rms_fn: Callable = media.rms_series):
        self.login = login
        self.db = db
        self.cfg = cfg
        live = cfg.live
        base = cfg.data_dir / "live" / login
        self.buffer = SegmentBuffer(base / "buffer", live.buffer_minutes * 60, live.buffer_max_mb * 1024 * 1024, live.segment_s)
        self.windows_dir = base / "windows"
        self.recorder = recorder_factory(login, base / "buffer")
        self.chat = chat_factory(login)
        self.detector = SpikeDetector(live)
        self.rms_fn = rms_fn
        self.live = False
        self.offline_polls = 0
        self.restart_failures = 0
        self.next_restart = 0.0
        self.processed: set[str] = set()

    # -- state -----------------------------------------------------------------
    def set_live(self, is_live: bool, now: float, info: Optional[dict] = None) -> None:
        if is_live:
            self.offline_polls = 0
            if not self.live:
                log.info("%s is LIVE (%s)", self.login, (info or {}).get("title", "")[:80])
                self.live = True
                self.detector.reset()
                self.detector.mark_start(now)
                self.chat.start()
                self.db.kv_set(f"live:{self.login}", {"live": True, "since": now, "title": (info or {}).get("title")})
        elif self.live:
            self.offline_polls += 1
            if self.offline_polls >= self.cfg.live.offline_grace_polls:
                log.info("%s went offline", self.login)
                self.live = False
                self.recorder.stop()
                self.chat.stop()
                self.db.kv_set(f"live:{self.login}", {"live": False, "since": now})

    def shutdown(self) -> None:
        self.recorder.stop()
        self.chat.stop()

    # -- loop --------------------------------------------------------------------
    def tick(self, now: float, campaign_ids: list[int]) -> list[int]:
        created: list[int] = []
        if self.live:
            self._ensure_recorder(now)
        for ts in self.chat.drain():
            self.detector.add_message(ts)
        self._process_segments()
        if self.live or self.detector.cluster is not None:
            for spike in self.detector.poll(now):
                created += self._on_spike(spike, campaign_ids)
        _deleted, overflow = self.buffer.cleanup(now)
        if overflow:
            alert(self.db, f"buffer_overflow:{self.login}",
                  f"{self.login}: live buffer exceeded {self.cfg.live.buffer_max_mb} MB; oldest segments dropped "
                  f"(lower live.quality or raise buffer_max_mb)", self.cfg.ops.alert_cooldown_h)
        return created

    def _ensure_recorder(self, now: float) -> None:
        if self.recorder.running():
            if self.recorder.started_at and now - self.recorder.started_at > 120:
                self.restart_failures = 0
            return
        if now < self.next_restart:
            return
        if self.recorder.started_at is not None:
            self.restart_failures += 1
            log.warning("recorder for %s exited (failure %d); restarting", self.login, self.restart_failures)
        self.recorder.stop()
        try:
            self.recorder.start()
        except OSError as e:
            log.error("cannot start recorder for %s: %s", self.login, e)
            self.db.log_error("capture", f"{self.login}: {e}")
        self.next_restart = now + min(MAX_RESTART_BACKOFF_S, 10 * (2 ** self.restart_failures))

    def _process_segments(self) -> None:
        for seg in self.buffer.finalized(recording=self.recorder.running()):
            if seg.path.name in self.processed:
                continue
            self.processed.add(seg.path.name)
            self.db.heartbeat(f"segments:{self.login}", seg.path.name)
            try:
                rms = self.rms_fn(seg.path, hop_s=1.0)
            except media.MediaError as e:
                log.warning("rms failed for %s: %s", seg.path.name, e)
                continue
            for i, v in enumerate(rms):
                self.detector.add_audio(seg.start + i, float(v))
        if len(self.processed) > 1000:
            live_names = {s.path.name for s in self.buffer.segments()}
            self.processed &= live_names

    def intensity(self, t0: float, t1: float) -> str:
        """0-9 per second over [t0, t1) (epoch): chat messages/s (70 %) + audio level (30 %)."""
        secs = range(int(t0), int(t1))
        chat = [self.detector.counts.get(t, 0) for t in secs]
        audio = [self.detector.audio.get(t, 0.0) for t in secs]
        cmax, amax = max(chat or [0]) or 1, max(audio or [0.0]) or 1.0
        return intensity_string([0.7 * c / cmax + 0.3 * a / amax for c, a in zip(chat, audio)])

    def _on_spike(self, spike: Spike, campaign_ids: list[int]) -> list[int]:
        live = self.cfg.live
        t0, t1 = spike.peak - live.pre_s, spike.peak + live.post_s
        out = self.windows_dir / f"win_{int(spike.peak)}.ts"
        try:
            path, media_start, coverage = self.buffer.extract(t0, t1, out, recording=self.recorder.running())
        except media.MediaError as e:
            self.db.log_error("capture", f"{self.login} window extract failed: {e}")
            return []
        if path is None or coverage < live.min_coverage:
            log.info("%s spike at %d skipped: coverage %.0f%% (ad break / reconnect gap?)", self.login, spike.peak, coverage * 100)
            if path is not None:
                path.unlink(missing_ok=True)
            return []
        try:
            dur = media.probe(path).duration
        except media.MediaError:
            dur = t1 - media_start
        win_start = max(0.0, t0 - media_start)
        win_end = min(dur, t1 - media_start)
        signals = {"z": spike.z, "rate": spike.rate, "audio_boost": spike.audio_boost, "peak_epoch": spike.peak,
                   "coverage": round(coverage, 3)}
        ids = []
        for cid in campaign_ids:
            name = self.db.campaign_name(cid)
            camp = self.cfg.campaign(name) if name else None
            story = camp is not None and camp.effective_layout() == "headline"
            sig = dict(signals)
            if story:  # per-second chat/audio intensity for the story editor
                sig["intensity"] = self.intensity(media_start + win_start, media_start + win_end)
            ids.append(self.db.insert(
                "candidates", campaign_id=cid, source_key=f"twitch:{self.login}", streamer=self.login,
                media_path=str(path), media_offset=media_start, win_start=round(win_start, 2), win_end=round(win_end, 2),
                peak_t=round(spike.peak - media_start, 2), score=spike.score, edit_style="story" if story else "standard",
                signals_json=dumps(sig), status="new",
            ))
        log.info("%s spike z=%.1f boost=%s -> candidates %s", self.login, spike.z, spike.audio_boost, ids)
        return ids


class CaptureService:
    def __init__(self, cfgm: ConfigManager, db: Database, helix: Optional[HelixClient],
                 recorder_factory: Optional[Callable[[str, Path], SegmentRecorder]] = None,
                 chat_factory: Optional[Callable[[str], TwitchChat]] = None,
                 rms_fn: Callable = media.rms_series, keyless_checker: Optional[StreamlinkLiveChecker] = None,
                 executor: Optional[ThreadPoolExecutor] = None):
        self.cfgm = cfgm
        self.db = db
        self.helix = helix
        live = cfgm.get().live
        self.keyless = keyless_checker or StreamlinkLiveChecker(live.keyless_check_timeout_s, extra_args=live.streamlink_args)
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-check")
        self.helix_disabled_until = 0.0
        # per-channel keyless state
        self.kl_next: dict[str, float] = {}
        self.kl_failures: dict[str, int] = {}
        self.kl_first_fail: dict[str, float] = {}
        self.kl_pending: dict[str, Future] = {}
        self.kl_died_checked: set[str] = set()
        cfg = cfgm.get()
        self.recorder_factory = recorder_factory or (lambda login, d: SegmentRecorder(login, d, self.cfg.live))
        self.chat_factory = chat_factory or (lambda login: TwitchChat(login, cfg.live.irc_host, cfg.live.irc_port, cfg.live.irc_tls))
        self.rms_fn = rms_fn
        self.monitors: dict[str, StreamerMonitor] = {}
        self.last_poll = 0.0
        self.poll_failures = 0
        self._stop = False
        self._cfg_version = -1

    @property
    def cfg(self) -> AppConfig:
        return self.cfgm.get()

    @classmethod
    def from_env(cls, cfgm: ConfigManager, db: Database) -> "CaptureService":
        """Helix when TWITCH_CLIENT_ID/SECRET are set; otherwise keyless (streamlink) live checks."""
        helix = HelixClient.from_env() if has_helix_keys() else None
        log.info("twitch live status: %s", "Helix API" if helix else
                 f"keyless mode (streamlink --json every {cfgm.get().live.keyless_poll_interval_s}s)")
        return cls(cfgm, db, helix)

    @property
    def mode(self) -> str:
        return "helix" if self.helix is not None and time.time() >= self.helix_disabled_until else "keyless"

    def streamer_campaigns(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for camp in self.cfg.active_campaigns("live_twitch"):
            cid = self.db.campaign_id(camp.name)
            if cid is None:
                continue
            for login in camp.twitch_source.streamers:
                out.setdefault(login, []).append(cid)
        return out

    def sync(self) -> dict[str, list[int]]:
        if self.cfgm.version != self._cfg_version:
            self.db.sync_campaigns(self.cfg.campaigns)
            self._cfg_version = self.cfgm.version
        mapping = self.streamer_campaigns()
        for login in list(self.monitors):
            if login not in mapping:
                log.info("no active campaign watches %s any more; stopping", login)
                self.monitors.pop(login).shutdown()
                self.db.kv_set(f"live:{login}", {"live": False, "since": time.time()})
        for login in mapping:
            if login not in self.monitors:
                self.monitors[login] = StreamerMonitor(login, self.cfg, self.db, self.recorder_factory, self.chat_factory, self.rms_fn)
        return mapping

    def poll_live(self, now: float) -> None:
        if not self.monitors:
            return
        if self.helix is None or now < self.helix_disabled_until:
            self.poll_keyless(now)
            return
        backoff = min(600.0, self.cfg.live.poll_interval_s * (2 ** self.poll_failures)) if self.poll_failures else 0
        if now - self.last_poll < max(self.cfg.live.poll_interval_s, backoff):
            return
        self.last_poll = now
        try:
            status = self.helix.live_streams(list(self.monitors))
        except AuthError as e:
            self.poll_failures = 0
            self.helix_disabled_until = now + 3600
            alert(self.db, "twitch_auth", f"Twitch Helix auth failed ({e}); using keyless mode (streamlink) for the next hour.",
                  self.cfg.ops.alert_cooldown_h)
            self.poll_keyless(now)
            return
        except TransientError as e:
            self.poll_failures += 1
            log.warning("helix poll failed (%d): %s", self.poll_failures, e)
            return
        self.poll_failures = 0
        for login, info in status.items():
            self.monitors[login].set_live(info is not None, now, info)

    # ------------------------------------------------------------------ keyless (no Twitch app)
    def _recording_fresh(self, login: str, now: float) -> bool:
        mon = self.monitors[login]
        if not (mon.live and mon.recorder.running()):
            return False
        age = self.db.heartbeat_age(f"segments:{login}", now)
        started = mon.recorder.started_at or now
        return (age is not None and age < 60) or (age is None and now - started < 120)

    def poll_keyless(self, now: float) -> None:
        """One `streamlink --json` check per channel, every 90 s, in a background thread."""
        live = self.cfg.live
        for login, fut in list(self.kl_pending.items()):
            if not fut.done():
                continue
            del self.kl_pending[login]
            if login not in self.monitors:
                continue
            try:
                info = fut.result()
            except TransientError as e:
                self._keyless_failed(login, str(e), now)
                continue
            except Exception as e:  # unexpected parse/runtime problem: treat like a failed check
                self._keyless_failed(login, repr(e), now)
                continue
            if self.kl_failures.get(login):
                log.info("keyless check for %s recovered after %d failure(s)", login, self.kl_failures[login])
                clear_alert(self.db, f"keyless_check:{login}")
            self.kl_failures[login] = 0
            self.kl_first_fail.pop(login, None)
            self.kl_next[login] = now + live.keyless_poll_interval_s
            self.monitors[login].set_live(info is not None, now, info)
        for login, mon in self.monitors.items():
            recorder_died = (mon.live and mon.recorder.started_at is not None  # started before, now gone:
                             and not mon.recorder.running())                 # stream ended, or a reconnect?
            if not recorder_died:
                self.kl_died_checked.discard(login)
            force = recorder_died and login not in self.kl_died_checked and not self.kl_failures.get(login)
            if login in self.kl_pending or (now < self.kl_next.get(login, 0) and not force):
                continue
            if force:
                self.kl_died_checked.add(login)  # one immediate re-check per recorder exit
            if self._recording_fresh(login, now):
                # segments keep arriving: it's live; skip the extra streamlink process
                self.kl_next[login] = now + live.keyless_poll_interval_s
                continue
            self.kl_pending[login] = self.executor.submit(self.keyless.check, login)

    def _keyless_failed(self, login: str, err: str, now: float) -> None:
        live = self.cfg.live
        n = self.kl_failures.get(login, 0) + 1
        self.kl_failures[login] = n
        first = self.kl_first_fail.setdefault(login, now)
        delay = min(live.keyless_max_backoff_s, live.keyless_poll_interval_s * (2 ** (n - 1)))
        self.kl_next[login] = now + delay
        log.warning("keyless live check for %s failed (%d, next in %ds): %s", login, n, delay, err)
        if now - first >= live.keyless_alert_after_min * 60:
            alert(self.db, f"keyless_check:{login}",
                  f"Twitch live check for {login} has failed for {(now - first) / 60:.0f} min (streamlink): {err[:200]}. "
                  "Try `pip install -U streamlink` on the server.", self.cfg.ops.alert_cooldown_h, now=now)

    def tick(self, now: Optional[float] = None) -> list[int]:
        now = now or time.time()
        mapping = self.sync()
        self.db.heartbeat("capture", ",".join(f"{l}:{'live' if m.live else 'off'}" for l, m in self.monitors.items()))
        self.poll_live(now)
        created: list[int] = []
        for login, mon in self.monitors.items():
            try:
                created += mon.tick(now, mapping.get(login, []))
            except Exception as e:
                log.exception("monitor %s tick failed", login)
                self.db.log_error("capture", f"{login}: {e!r}")
        return created

    def run_forever(self) -> int:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_stop", True))
        log.info("capture started")
        try:
            while not self._stop:
                try:
                    self.tick()
                except Exception as e:
                    log.exception("capture tick failed")
                    self.db.log_error("capture", repr(e))
                time.sleep(1.0)
        finally:
            for m in self.monitors.values():
                m.shutdown()
            self.executor.shutdown(wait=False, cancel_futures=True)
        return 0
