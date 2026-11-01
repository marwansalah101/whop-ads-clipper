"""Telegram bot service: outbox delivery (quiet hours aware), submission buttons,
09:00 Cairo digest + daily summary, owner commands, and ops checks."""
from __future__ import annotations

import logging
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

from .alerts import alert
from .auth.telegram import owner_chat_id
from .config import AppConfig, ConfigManager
from .db import Database, loads
from .errors import AuthError, TransientError
from .ops import check_disk, check_queues, check_services, hygiene
from . import availability
from .post.lifecycle import URGENT_KINDS, PLATFORM_LABEL, promote_public, studio_url, submit_button
from .scheduler import Scheduler
from .telegram_api import TelegramClient
from .timeutil import fmt_local, is_quiet
from .track import daily_summary

log = logging.getLogger(__name__)

EXIT_CONFIG = 2
MAX_SEND_ATTEMPTS = 5
PLATFORM_SHORT = {"youtube": "YT", "instagram": "IG", "tiktok": "TT"}


class Bot:
    def __init__(self, cfgm: ConfigManager, db: Database, client: TelegramClient, chat_id: int):
        self.cfgm = cfgm
        self.db = db
        self.client = client
        self.chat_id = chat_id
        self._stop = False
        self.offset: Optional[int] = db.kv_get("bot:offset")
        cfg = cfgm.get()
        self.sched = Scheduler(db, "bot")
        self.sched.daily("digest", cfg.owner.digest_time, cfg.owner.tz, self.send_digest)
        self.sched.every("ops", 300, self.run_ops)
        self.sched.every("hygiene", 24 * 3600, lambda now: hygiene(self.db, self.cfg, now))
        if cfg.analytics.enabled:
            self.sched.weekly("perf_report", cfg.analytics.report_weekday, cfg.analytics.report_time, cfg.owner.tz,
                              self.send_performance_report)
            self.sched.weekly("own_refs", cfg.analytics.report_weekday, cfg.analytics.report_time, cfg.owner.tz,
                              self.add_own_refs)

    @property
    def cfg(self) -> AppConfig:
        return self.cfgm.get()

    @classmethod
    def from_env(cls, cfgm: ConfigManager, db: Database) -> "Bot":
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        chat = owner_chat_id(cfgm.get().tokens_dir)
        try:
            client = TelegramClient(token)
            client.get_me()
        except AuthError as e:
            log.critical("FATAL: %s", e)
            print(f"FATAL: {e}", file=sys.stderr)
            sys.exit(EXIT_CONFIG)
        if chat is None:
            msg = "owner chat not linked: run `python -m clipper.auth telegram`"
            log.critical("FATAL: %s", msg)
            print(f"FATAL: {msg}", file=sys.stderr)
            sys.exit(EXIT_CONFIG)
        return cls(cfgm, db, client, chat)

    # ------------------------------------------------------------------ loop
    def quiet(self, now: float) -> bool:
        return is_quiet(now, self.cfg.owner.tz, self.cfg.owner.quiet_hours)

    def tick(self, now: Optional[float] = None, poll_timeout: int = 0) -> None:
        now = now or time.time()
        self.db.heartbeat("bot")
        self.sched.run_pending(now)  # digest first so held messages are batched, not flushed one by one
        self.submission_watch(now)
        self.deliver_pending(now)
        self.poll_updates(poll_timeout)

    def run_forever(self) -> int:
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_stop", True))
        log.info("bot started")
        backoff = 1.0
        while not self._stop:
            try:
                self.tick(poll_timeout=20)
                backoff = 1.0
            except TransientError as e:
                log.warning("telegram transient error: %s", e)
                time.sleep(min(60, e.retry_after or backoff))
                backoff = min(60, backoff * 2)
            except Exception as e:
                log.exception("bot tick failed")
                self.db.log_error("bot", repr(e))
                time.sleep(min(60, backoff))
                backoff = min(60, backoff * 2)
        return 0

    # ------------------------------------------------------------------ outbox
    def _send(self, row) -> None:
        buttons = loads(row["buttons_json"])
        if row["file_path"]:
            fp = Path(row["file_path"])
            if not fp.is_file():
                self.client.send_message(self.chat_id, row["text"] + "\n\n(video file missing on server)", buttons)
                return
            # caption limit is 1024: media with short caption, full text (and buttons) as a separate message
            if fp.suffix.lower() in (".jpg", ".jpeg", ".png"):
                self.client.send_photo(self.chat_id, fp, caption=row["text"][:1000])
            else:
                self.client.send_video(self.chat_id, fp, caption=row["text"][:1000])
            self.client.send_message(self.chat_id, row["text"], buttons)
        else:
            self.client.send_message(self.chat_id, row["text"], buttons)

    def deliver_pending(self, now: float) -> int:
        """Send queued notifications.  Submission-related kinds go out immediately, even in quiet hours."""
        quiet = self.quiet(now)
        sent = 0
        if quiet:
            marks = ",".join("?" for _ in URGENT_KINDS)
            rows = self.db.all(f"SELECT * FROM notifications WHERE status = 'pending' AND kind IN ({marks}) ORDER BY id LIMIT 20",
                               URGENT_KINDS)
        else:
            rows = self.db.all("SELECT * FROM notifications WHERE status = 'pending' ORDER BY id LIMIT 20")
        for row in rows:
            if row["post_id"] and (self.is_submitted(row["post_id"]) or self._stale_make_public(row)
                                   or self._stale_reminder(row)):
                self.db.execute("UPDATE notifications SET status='digested' WHERE id=?", (row["id"],))
                continue
            try:
                self._send(row)
            except TransientError:
                raise
            except Exception as e:
                attempts = row["attempts"] + 1
                status = "failed" if attempts >= MAX_SEND_ATTEMPTS else "pending"
                self.db.execute("UPDATE notifications SET attempts=?, status=? WHERE id=?", (attempts, status, row["id"]))
                log.error("notification %d send failed (%d): %s", row["id"], attempts, e)
                continue
            self.db.execute("UPDATE notifications SET status='sent', sent_at=? WHERE id=?", (now, row["id"]))
            sent += 1
        return sent

    def is_submitted(self, post_id: int) -> bool:
        return bool(self.db.scalar("SELECT 1 FROM submissions WHERE post_id = ?", (post_id,)))

    def _stale_reminder(self, row) -> bool:
        if row["kind"] != "submit_reminder":
            return False
        return self.db.scalar("SELECT submit_state FROM posts WHERE id = ?", (row["post_id"],)) != "pending"

    # ------------------------------------------------------------------ submission deadline
    def deadline_min(self, campaign_name: Optional[str]) -> int:
        camp = self.cfg.campaign(campaign_name or "")
        return camp.submit_deadline_min if camp else 30

    def submission_watch(self, now: float) -> tuple[int, int]:
        """One reminder 5 min before the deadline; expire YT/IG posts not submitted by the deadline."""
        rows = self.db.all(
            "SELECT p.id, p.platform, p.url, p.live_at, p.submit_reminded_at, k.name AS campaign, k.campaign_url "
            "FROM posts p JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
            "WHERE p.submit_state = 'pending' AND p.live_at IS NOT NULL")
        reminded = expired = 0
        for r in rows:
            if self.is_submitted(r["id"]):
                self.db.execute("UPDATE posts SET submit_state = 'submitted' WHERE id = ?", (r["id"],))
                continue
            deadline = self.deadline_min(r["campaign"]) * 60
            age = now - r["live_at"]
            if age >= deadline and r["platform"] != "tiktok":
                self.db.execute("UPDATE posts SET submit_state = 'expired_unsubmitted', updated_at = ? WHERE id = ?", (now, r["id"]))
                log.warning("post %d not submitted within %d min: expired_unsubmitted", r["id"], deadline // 60)
                expired += 1
                continue
            if r["submit_reminded_at"] is None and age >= max(60, deadline - 5 * 60):
                left = max(0, int((deadline - age) // 60))
                self.db.notify(
                    "submit_reminder",
                    f"⏰ {left} min left to submit #{r['id']} ({PLATFORM_LABEL.get(r['platform'], r['platform'])}, {r['campaign']})\n"
                    f"{r['url'] or '(your TikTok post)'}\nSubmit here: {r['campaign_url']}",
                    buttons=submit_button(r["id"]), post_id=r["id"])
                self.db.execute("UPDATE posts SET submit_reminded_at = ? WHERE id = ?", (now, r["id"]))
                reminded += 1
        return reminded, expired

    def _stale_make_public(self, row) -> bool:
        if row["kind"] != "make_public":
            return False
        return self.db.scalar("SELECT status FROM posts WHERE id = ?", (row["post_id"],)) != "pending_public"

    def pending_public_posts(self, post_ids: Optional[set] = None, older_than: Optional[float] = None) -> list:
        rows = self.db.all(
            "SELECT p.id, p.external_id, p.url, p.published_at, k.name AS campaign FROM posts p "
            "JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
            "WHERE p.status = 'pending_public' AND p.platform = 'youtube' ORDER BY p.published_at")
        return [r for r in rows if (post_ids and r["id"] in post_ids) or (older_than is not None and r["published_at"] <= older_than)]

    # ------------------------------------------------------------------ digest
    def unsubmitted_posts(self, limit: int = 30) -> list:
        return self.db.all(
            "SELECT p.id, p.platform, p.url, p.published_at, k.name AS campaign, k.campaign_url FROM posts p "
            "JOIN clips c ON c.id = p.clip_id JOIN campaigns k ON k.id = c.campaign_id "
            "LEFT JOIN submissions s ON s.post_id = p.id "
            "WHERE p.status IN ('published','handoff_sent') AND s.id IS NULL AND p.published_at >= ? "
            "AND (p.submit_state IS NULL OR p.submit_state = 'pending') "
            "ORDER BY p.published_at LIMIT ?",
            (time.time() - 14 * 86400, limit),
        )

    def send_digest(self, now: float) -> None:
        held = self.db.all("SELECT * FROM notifications WHERE status = 'pending' ORDER BY id")
        alerts = [r for r in held if r["kind"] == "alert"]
        tiktoks = [r for r in held if r["kind"] == "tiktok"]
        held_public = {r["post_id"] for r in held if r["kind"] == "make_public"}
        reminder_s = self.cfg.platforms.youtube.pending_public_reminder_h * 3600
        to_publish = self.pending_public_posts(held_public, older_than=now - reminder_s)
        errors = self.db.scalar("SELECT COUNT(*) FROM errors WHERE ts >= ?", (now - 12 * 3600,)) or 0
        unsub = self.unsubmitted_posts()
        lines = [f"☀️ Morning digest — {fmt_local(now, self.cfg.owner.tz)}",
                 f"Unsubmitted posts: {len(unsub)} · Make public: {len(to_publish)} · TikToks to post: {len(tiktoks)} "
                 f"· errors (12h): {errors}"]
        if alerts:
            lines.append("\nOvernight alerts:")
            lines += [f"• {r['text'].lstrip('⚠️ ')[:300]}" for r in alerts[:15]]
            if len(alerts) > 15:
                lines.append(f"…and {len(alerts) - 15} more")
        buttons = []
        if unsub:
            lines.append("\nTap after submitting on Whop:")
            for r in unsub:
                lines.append(f"#{r['id']} {PLATFORM_SHORT.get(r['platform'], r['platform'])} {r['campaign']}: "
                             f"{r['url'] or '(TikTok: post manually)'}\n   submit → {r['campaign_url']}")
                buttons.append([{"text": f"✅ Submitted #{r['id']} {PLATFORM_SHORT.get(r['platform'], '')}",
                                 "callback_data": f"sub:{r['id']}"}])
        self.client.send_message(self.chat_id, "\n".join(lines), buttons or None)
        ready = self.ready_count()
        av = availability.state(self.db, self.cfg, now)
        self.client.send_message(self.chat_id, f"📦 Ready queue: {ready} post(s). {availability.describe(av, self.cfg.owner.tz)}\n"
                                               "Open a window when you can submit within the deadline:", availability.keyboard())
        if to_publish:
            plines = ["🔒 Make these YouTube Shorts public in Studio (Visibility → Public), then tap Done:"]
            pbuttons = []
            for r in to_publish[:20]:
                age_h = (now - r["published_at"]) / 3600
                flag = f" ⚠️ private for {age_h:.0f}h" if age_h >= reminder_s / 3600 else ""
                plines.append(f"#{r['id']} {r['campaign']}{flag}\n   {studio_url(r['external_id'])}")
                pbuttons.append([{"text": f"Studio #{r['id']}", "url": studio_url(r["external_id"])},
                                 {"text": f"✅ Done #{r['id']}", "callback_data": f"pub:{r['id']}"}])
            self.client.send_message(self.chat_id, "\n".join(plines), pbuttons)
        # alerts, handoffs and make-public requests are covered by the digest; TikToks still need their file
        for r in held:
            if r["kind"] in ("alert", "handoff"):
                self.db.execute("UPDATE notifications SET status='digested', sent_at=? WHERE id=?", (now, r["id"]))
        self.client.send_message(self.chat_id, daily_summary(self.db, self.cfg, now))

    # ------------------------------------------------------------------ updates
    def poll_updates(self, timeout: int) -> int:
        updates = self.client.get_updates(self.offset, timeout=timeout)
        for upd in updates:
            self.offset = upd["update_id"] + 1
            try:
                self.handle_update(upd)
            except TransientError:
                raise
            except Exception:
                log.exception("failed handling update %s", upd.get("update_id"))
        if updates:
            self.db.kv_set("bot:offset", self.offset)
        return len(updates)

    def _from_owner(self, chat_id) -> bool:
        return int(chat_id) == int(self.chat_id)

    def handle_update(self, upd: dict) -> None:
        cq = upd.get("callback_query")
        if cq:
            msg = cq.get("message") or {}
            if not self._from_owner(msg.get("chat", {}).get("id", 0)):
                return
            self.handle_callback(cq)
            return
        msg = upd.get("message")
        if msg and self._from_owner(msg.get("chat", {}).get("id", 0)):
            if self.handle_addref_message(msg):
                return
            self.handle_command((msg.get("text") or "").strip())

    def handle_callback(self, cq: dict) -> None:
        data = cq.get("data", "")
        msg = cq.get("message") or {}
        if data.startswith("pub:"):
            self.handle_public_done(cq, data, msg)
            return
        if data.startswith("avail:"):
            self.handle_availability(cq, data)
            return
        if data.startswith(("appr:", "ref:")):
            self.handle_review_button(cq, data, msg)
            return
        if not data.startswith("sub:"):
            self.client.answer_callback(cq["id"])
            return
        try:
            post_id = int(data.split(":", 1)[1])
        except ValueError:
            self.client.answer_callback(cq["id"], "bad button")
            return
        if not self.db.scalar("SELECT 1 FROM posts WHERE id = ?", (post_id,)):
            self.client.answer_callback(cq["id"], "unknown post")
            return
        self.db.execute("INSERT OR IGNORE INTO submissions(post_id, submitted_at) VALUES(?,?)", (post_id, time.time()))
        state = self.db.scalar("SELECT submit_state FROM posts WHERE id = ?", (post_id,))
        if state == "expired_unsubmitted":
            self.db.execute("UPDATE posts SET submit_state = 'submitted_late' WHERE id = ?", (post_id,))
            self.client.answer_callback(cq["id"], f"#{post_id} recorded, but after the deadline (late)")
        else:
            self.db.execute("UPDATE posts SET submit_state = 'submitted' WHERE id = ?", (post_id,))
            self.client.answer_callback(cq["id"], f"Post #{post_id} marked submitted")
        kb = (msg.get("reply_markup") or {}).get("inline_keyboard") or []
        new_kb = [[b if b.get("callback_data") != data else {"text": f"☑️ Submitted #{post_id}", "callback_data": "noop"}
                   for b in row] for row in kb]
        try:
            self.client.edit_markup(self.chat_id, msg["message_id"], new_kb)
        except Exception as e:  # message too old etc. -- the DB update is what matters
            log.info("could not edit markup: %s", e)
        log.info("post %d marked submitted", post_id)

    # ------------------------------------------------------------------ approval + style refs
    def handle_review_button(self, cq: dict, data: str, msg: dict) -> None:
        from . import approval, style_kb

        parts = data.split(":")
        if len(parts) != 3:
            self.client.answer_callback(cq["id"], "bad button")
            return
        kind, action, key = parts
        if kind == "appr":
            try:
                clip_id = int(key)
            except ValueError:
                self.client.answer_callback(cq["id"], "bad button")
                return
            if action == "ok":
                text, label = approval.approve(self.db, self.cfg, clip_id), f"☑️ Approved #{clip_id}"
            elif action == "no":
                text, label = approval.reject(self.db, clip_id), f"🗑 Rejected #{clip_id}"
            elif action == "hl":
                text, label = approval.request_new_headline(self.db, clip_id), f"🔁 New headline #{clip_id}"
            else:
                self.client.answer_callback(cq["id"], "bad button")
                return
        else:
            status = {"ok": "approved", "no": "rejected"}.get(action)
            if status is None:
                self.client.answer_callback(cq["id"], "bad button")
                return
            ref = style_kb.set_status(self.cfg, key, status)
            text = f"{key} {status}" if ref else f"{key} not found (already handled?)"
            label = f"☑️ {key} {status}"
        self.client.answer_callback(cq["id"], text[:190])
        ok = not text.startswith(("unknown", "clip #", "campaign")) and "not found" not in text
        if ok:
            try:
                self.client.edit_markup(self.chat_id, msg["message_id"], [[{"text": label, "callback_data": "noop"}]])
            except Exception as e:
                log.info("could not edit markup: %s", e)
        log.info("review button %s: %s", data, text)

    def handle_addref_message(self, msg: dict) -> bool:
        """/addref: a video with caption /addref, /addref as a reply to a video, or /addref then a video (10 min)."""
        from . import style_kb
        from .telegram_api import MAX_DOWNLOAD

        text = (msg.get("text") or msg.get("caption") or "").strip()
        is_cmd = text.split()[0].split("@")[0].lower() == "/addref" if text else False
        notes = text.split(None, 1)[1] if is_cmd and len(text.split(None, 1)) > 1 else ""
        video = self._video_of(msg)
        if is_cmd and video is None and msg.get("reply_to_message"):
            video = self._video_of(msg["reply_to_message"])
        if video is None:
            if is_cmd:
                self.db.kv_set("bot:addref_armed", {"ts": time.time(), "notes": notes})
                self.client.send_message(self.chat_id, "Send or forward the reference video now (max 20 MB).")
                return True
            return False
        if not is_cmd:
            armed = self.db.kv_get("bot:addref_armed")
            if not armed or time.time() - float(armed.get("ts", 0)) > 600:
                return False
            notes = armed.get("notes") or (msg.get("caption") or "")
        self.db.kv_delete("bot:addref_armed")
        if (video.get("file_size") or 0) > MAX_DOWNLOAD:
            self.client.send_message(self.chat_id, "That video is over Telegram's 20 MB bot download limit. Copy it to "
                                                   "the server and run: python -m clipper addref <file> --notes \"...\"")
            return True
        dest = style_kb.inbox_dir(self.cfg) / f"tg{msg.get('message_id', int(time.time()))}.mp4"
        try:
            self.client.download_file(video["file_id"], dest)
        except ValueError as e:
            self.client.send_message(self.chat_id, f"Could not fetch the video: {e}")
            return True
        style_kb.enqueue(self.cfg, dest, notes)
        self.client.send_message(self.chat_id, "📚 Got it: analysing the video; the draft ref comes back for approval.")
        return True

    @staticmethod
    def _video_of(msg: dict) -> Optional[dict]:
        if msg.get("video"):
            return msg["video"]
        doc = msg.get("document") or msg.get("animation")
        if doc and str(doc.get("mime_type", "")).startswith("video/"):
            return doc
        return None

    def add_own_refs(self, now: float) -> None:
        from . import style_kb

        added = style_kb.refresh_own_refs(self.db, self.cfg, now)
        if added:
            self.client.send_message(self.chat_id, f"📚 Added your top post(s) as style refs: {', '.join(added)}")

    def handle_public_done(self, cq: dict, data: str, msg: dict) -> None:
        try:
            post_id = int(data.split(":", 1)[1])
        except ValueError:
            self.client.answer_callback(cq["id"], "bad button")
            return
        status = self.db.scalar("SELECT status FROM posts WHERE id = ?", (post_id,))
        if status is None:
            self.client.answer_callback(cq["id"], "unknown post")
            return
        if promote_public(self.db, post_id):
            self.client.answer_callback(cq["id"], f"#{post_id} marked public; submission message coming")
            log.info("post %d marked public by owner", post_id)
        else:
            self.client.answer_callback(cq["id"], f"#{post_id} already {status}")
        kb = (msg.get("reply_markup") or {}).get("inline_keyboard") or []
        new_kb = [[b if b.get("callback_data") != data else {"text": f"☑️ Public #{post_id}", "callback_data": "noop"}
                   for b in row] for row in kb]
        try:
            self.client.edit_markup(self.chat_id, msg["message_id"], new_kb)
        except Exception as e:
            log.info("could not edit markup: %s", e)

    def handle_availability(self, cq: dict, data: str) -> None:
        now = time.time()
        arg = data.split(":", 1)[1]
        if arg == "stop":
            availability.stop(self.db, self.cfg, now)
            self.client.answer_callback(cq["id"], "Stopped: clips stay in the ready queue")
        else:
            try:
                minutes = int(arg)
            except ValueError:
                self.client.answer_callback(cq["id"], "bad button")
                return
            availability.start(self.db, minutes, now)
            self.client.answer_callback(cq["id"], f"Available for {minutes // 60}h")
        av = availability.state(self.db, self.cfg, now)
        self.client.send_message(self.chat_id, f"{availability.describe(av, self.cfg.owner.tz)}\nReady queue: {self.ready_count()} post(s).")
        log.info("availability: %s", av)

    def ready_count(self) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM posts WHERE status = 'queued'") or 0)

    def send_performance_report(self, now: float) -> None:
        from .analytics.report import build_report

        for msg in build_report(self.db, self.cfg, now):
            for i in range(0, len(msg), 3800):  # Telegram limit 4096
                self.client.send_message(self.chat_id, msg[i:i + 3800])

    def handle_command(self, text: str) -> None:
        parts = text.split()
        if not parts:
            return
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].lower() if len(parts) > 1 else ""
        if cmd in ("/start", "/help"):
            self.client.send_message(self.chat_id, "Commands: /available /stop /stats /status /pending /summary /pause <platform> "
                                                   "/resume <platform> /approvals /addref [notes] (with or before a video)",
                                     availability.keyboard())
        elif cmd == "/approvals":
            self.send_pending_approvals()
        elif cmd == "/available":
            av = availability.state(self.db, self.cfg, time.time())
            self.client.send_message(self.chat_id, f"{availability.describe(av, self.cfg.owner.tz)}\nReady queue: "
                                                   f"{self.ready_count()} post(s).", availability.keyboard())
        elif cmd == "/stop":
            availability.stop(self.db, self.cfg, time.time())
            self.client.send_message(self.chat_id, "⏹ Stopped: clips stay in the ready queue.")
        elif cmd == "/stats":
            self.send_performance_report(time.time())
        elif cmd == "/status":
            self.client.send_message(self.chat_id, self.status_text())
        elif cmd == "/summary":
            self.client.send_message(self.chat_id, daily_summary(self.db, self.cfg))
        elif cmd == "/pending":
            unsub = self.unsubmitted_posts()
            for r in self.pending_public_posts(older_than=time.time())[:15]:
                self.client.send_message(
                    self.chat_id, f"🔒 #{r['id']} YouTube — {r['campaign']} is still PRIVATE\n{studio_url(r['external_id'])}",
                    [[{"text": "Open YouTube Studio", "url": studio_url(r["external_id"])}],
                     [{"text": "✅ Done (it's public)", "callback_data": f"pub:{r['id']}"}]])
            if not unsub:
                self.client.send_message(self.chat_id, "Nothing waiting for submission 🎉")
            for r in unsub[:15]:
                self.client.send_message(
                    self.chat_id, f"#{r['id']} {r['platform']} — {r['campaign']}\n{r['url'] or '(TikTok)'}\nSubmit: {r['campaign_url']}",
                    [[{"text": "✅ Submitted", "callback_data": f"sub:{r['id']}"}]])
        elif cmd in ("/pause", "/resume") and arg in ("youtube", "instagram", "tiktok"):
            if cmd == "/pause":
                self.db.pause_platform(arg, "manual")
            else:
                self.db.resume_platform(arg)
            self.client.send_message(self.chat_id, f"{arg} {'paused' if cmd == '/pause' else 'resumed'}")
        else:
            self.client.send_message(self.chat_id, "Unknown command. /help")

    def send_pending_approvals(self) -> None:
        from . import approval

        rows = self.db.all("SELECT * FROM clips WHERE owner_state = 'pending' AND status = 'rendered' ORDER BY id LIMIT 10")
        if not rows:
            self.client.send_message(self.chat_id, "No clips waiting for approval.")
        for r in rows:
            name = self.db.campaign_name(r["campaign_id"])
            camp = self.cfg.campaign(name) if name else None
            if camp is not None:
                self.client.send_message(self.chat_id, approval.describe_clip(dict(r), camp), approval.buttons(r["id"]))

    def status_text(self) -> str:
        q = {(r["platform"], r["status"]): r["n"] for r in self.db.all(
            "SELECT platform, status, COUNT(*) AS n FROM posts GROUP BY platform, status")}
        lines = ["🛠 Status", availability.describe(availability.state(self.db, self.cfg, time.time()), self.cfg.owner.tz)]
        for p in ("youtube", "instagram", "tiktok"):
            paused = self.db.platform_paused(p)
            lines.append(f"{p}: queued {q.get((p, 'queued'), 0)}, published {q.get((p, 'published'), 0) + q.get((p, 'handoff_sent'), 0)}, "
                         f"awaiting public {q.get((p, 'pending_public'), 0)}, "
                         f"failed {q.get((p, 'failed'), 0)}" + (f" — PAUSED ({paused['reason'][:80]})" if paused else ""))
        c = {r["status"]: r["n"] for r in self.db.all("SELECT status, COUNT(*) AS n FROM clips GROUP BY status")}
        lines.append("clips: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) if c else "clips: none")
        from .progress import describe as describe_heartbeat

        for svc in ("worker", "poster", "capture"):
            lines.append(describe_heartbeat(self.db, svc))
        return "\n".join(lines)

    # ------------------------------------------------------------------ ops
    def run_ops(self, now: float) -> None:
        check_disk(self.db, self.cfg)
        check_queues(self.db, self.cfg, now)
        check_services(self.db, self.cfg, now)
        for p in ("youtube", "instagram"):
            paused = self.db.platform_paused(p)
            if paused:
                alert(self.db, f"paused_reminder:{p}", f"{p} queue is still paused: {paused['reason'][:200]}", 12)
        self.ready_nudge(now)

    def ready_nudge(self, now: float) -> bool:
        """Outside quiet hours, at most every 3 h: 'N clips ready' with the Available buttons."""
        if self.quiet(now) or availability.state(self.db, self.cfg, now).open:
            return False
        n = self.ready_count()
        last = float(self.db.kv_get("bot:ready_nudge_at", 0) or 0)
        if n == 0 or now - last < 3 * 3600:
            return False
        self.db.kv_set("bot:ready_nudge_at", now)
        self.db.notify("availability", f"📦 {n} post(s) ready. Tap when you can submit within the deadline:",
                       buttons=availability.keyboard())
        return True
