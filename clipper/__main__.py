"""CLI entry point: ``python -m clipper <command>``."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from .config import ConfigError, ConfigManager, default_config_path
from .db import Database
from .logging_setup import setup_logging

log = logging.getLogger("clipper")


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(Path.cwd() / ".env", override=False)


def _init(service: str, config: str):
    _load_env()
    try:
        cfgm = ConfigManager(config)
    except ConfigError as e:
        print(f"FATAL: {e}", file=sys.stderr)
        sys.exit(2)
    cfg = cfgm.get()
    setup_logging(service, cfg.data_dir / "logs", max_mb=cfg.ops.log_max_mb, backups=cfg.ops.log_backups)
    db = Database(cfg.data_dir / "clipper.db")
    db.sync_campaigns(cfg.campaigns)
    from .heavy import configure

    configure(cfg.data_dir)
    return cfgm, db


def cmd_worker(args) -> int:
    from .worker import Worker

    cfgm, db = _init("worker", args.config)
    Worker(cfgm, db).run_forever()
    return 0


def cmd_capture(args) -> int:
    from .capture.live import CaptureService

    cfgm, db = _init("capture", args.config)
    return CaptureService.from_env(cfgm, db).run_forever()


def cmd_poster(args) -> int:
    from .poster import Poster

    cfgm, db = _init("poster", args.config)
    return Poster.from_env(cfgm, db).run_forever()


def cmd_bot(args) -> int:
    from .bot import Bot

    cfgm, db = _init("bot", args.config)
    return Bot.from_env(cfgm, db).run_forever()


def cmd_check(args) -> int:
    """Validate config + every enabled platform token. Exit non-zero on any failure."""
    from .auth.validate import validate_all

    cfgm, db = _init("check", args.config)
    results = validate_all(cfgm.get(), db, refresh=True)
    bad = 0
    for r in results:
        print(f"{'OK  ' if r.ok else 'FAIL'} {r.name:<10} {r.detail}")
        bad += 0 if r.ok else 1
    return 1 if bad else 0


def cmd_check_config(args) -> int:
    try:
        cfg = ConfigManager(args.config).get()
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2
    print(f"config OK: {len(cfg.campaigns)} campaign(s), {len(cfg.active_campaigns())} active")
    return 0


def cmd_bench(args) -> int:
    """Time each heavy stage and print its peak RSS; exit 1 if any stage exceeds the worker limit."""
    from .bench import run_bench

    _init("bench", args.config)
    res = run_bench(args.config, seconds=args.seconds, skip_whisper=args.skip_whisper, limit_mb=args.limit_mb,
                    engine=args.engine)
    failed = [s for s, r in res["stages"].items() if not r.get("ok")]
    return 1 if res["over_limit"] or failed else 0


def cmd_twitch_vods(args) -> int:
    """List recent past broadcasts (Helix with keys, yt-dlp without)."""
    from .capture.twitch import HelixClient, has_helix_keys
    from .capture.vods import ChannelNotFound, list_vods

    _load_env()
    helix = HelixClient.from_env() if has_helix_keys() else None
    try:
        vods = list_vods(args.channel.lower().lstrip("#"), limit=args.limit, helix=helix)
    except ChannelNotFound as e:
        print(e, file=sys.stderr)
        return 1
    print(f"{len(vods)} VOD(s) for {args.channel} via {'Helix' if helix else 'yt-dlp (keyless)'}:")
    for v in vods:
        mins = f"{v.duration_s / 60:.0f} min" if v.duration_s else "?"
        print(f"  {v.id:<14} {mins:>8}  {v.url}  {v.title[:60]}")
    return 0


def cmd_rerender(args) -> int:
    """Rebuild a campaign's unposted clips in the headline/story style (the worker renders them)."""
    from .rerender import rerender_campaign

    cfgm, db = _init("rerender", args.config)
    stats = rerender_campaign(db, cfgm.get(), args.campaign, include_restyled=args.all, dry_run=args.dry_run,
                              limit=args.limit)
    if args.dry_run:
        print(f"{stats['eligible']} clip(s) would be rebuilt: {stats.get('clip_ids')}; "
              f"{stats['skipped_posted']} already posted (never touched)")
    else:
        pq = stats["purged"]
        print(f"ready queue: {pq['old_style']} old-layout clip(s) removed, {pq['to_approval']} sent for approval")
        for clip_id, outcome, note in stats["clips"]:
            print(f"  clip {clip_id}: {outcome}" + (f"  [{note}]" if note else ""))
        print(f"rebuilt {stats['rebuilt']} of {stats['eligible']} clip(s) via {stats['selector']} "
              f"({stats['fallback']} as fallback); {stats['kept_old']} left unchanged; "
              f"{stats['skipped_posted']} already posted (never touched). The worker re-gates and renders them.")
    return 0


def cmd_addref(args) -> int:
    """Analyse a reference video and draft a style ref (status draft; approve it in Telegram)."""
    import yaml

    from .style_kb import add_draft

    cfgm, db = _init("addref", args.config)
    if not Path(args.video).is_file():
        print(f"no such file: {args.video}", file=sys.stderr)
        return 1
    entry = add_draft(db, cfgm.get(), args.video, args.notes or "")
    print(yaml.safe_dump(entry, allow_unicode=True, sort_keys=False))
    print(f"draft {entry['id']} saved to data/refs/refs_local.yaml; Approve/Reject it in Telegram.")
    return 0


def cmd_reanalyze(args) -> int:
    """Re-run detection + story selection on a campaign's sources with the current pipeline."""
    from .reanalyze import reanalyze
    from .worker import Worker

    cfgm, db = _init("reanalyze", args.config)
    worker = None if args.dry_run else Worker(cfgm, db, startup=False)
    res = reanalyze(db, cfgm.get(), args.campaign, worker=worker, source_id=args.source, full=args.full,
                    dry_run=args.dry_run)
    pq = res["purged"]
    if not args.dry_run:
        print(f"ready queue: {pq['old_style']} old-layout clip(s) removed, {pq['to_approval']} sent for approval")
    for s in res["sources"]:
        print(f"source {s['source']} ({s['duration_min']:.0f} min, target {s['target']} candidates): "
              f"keep {len(s['keep'])} posted/approved clip(s) {s['keep'] or ''}, "
              f"{'would discard' if args.dry_run else 'discarded'} {len(s['discard'])} {s['discard'] or ''}"
              + (f", {len(s['busy'])} rendering right now (left alone)" if s["busy"] else ""))
        if not args.dry_run:
            sel = s["selection"]
            print(f"  detected {s['detected']} -> selected {sel['kept']} via {sel['selector']} "
                  f"({sel['fallback']} single-segment/rule fallbacks, {sel['dropped']} dropped)")
            print(f"  funnel {s['funnel']}")
    if not args.dry_run:
        print("The worker now gates and renders the new clips (about 2-3 min each) and sends them for approval.")
    return 0


def cmd_preview_headline(args) -> int:
    """Headline over a sample frame in the real layout, as a PNG (tune `headline:` in config.yaml)."""
    from .preview import preview_headline

    cfgm, _db = _init("preview", args.config)
    out = preview_headline(cfgm.get(), args.text, frame=args.frame, out=args.out)
    print(f"wrote {out}")
    return 0


def cmd_preview_clip(args) -> int:
    """Render an existing clip in the current style to data/renders/preview/ (no DB changes).
    --new-headline regenerates headline + caption first (printed, used for the preview); --save writes them."""
    from .approval import save_copy
    from .preview import new_copy, preview_clip
    from .worker import Worker

    cfgm, db = _init("preview", args.config)
    worker = Worker(cfgm, db, startup=False)
    headline = None
    if args.new_headline:
        res = new_copy(worker, args.clip_id)
        r = res.get("rating") or {}
        print(f"old headline: {res['old_headline']}")
        print(f"new headline: {res['headline']}")
        print(f"old caption:  {res['old_caption']!r}")
        print(f"new caption:  {res['caption']!r}")
        print(f"hashtags:     {' '.join(res['hashtags'])}")
        print(f"source: {res['source']}" + (f", self-check {r.get('headline')}/10 headline, {r.get('caption')}/10 caption"
                                           f" ({r.get('why', '')})" if r else ""))
        if res.get("problems"):
            print(f"note: the LLM's last attempt broke: {'; '.join(res['problems'])[:300]}")
        headline = res["headline"]
        if args.save:
            print(save_copy(db, args.clip_id, res))
    elif args.save:
        print("--save needs --new-headline")
        return 2
    if not args.no_render:
        out = preview_clip(worker, args.clip_id, headline=headline)
        print(f"wrote {out} and {out.with_suffix('.png')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clipper")
    p.add_argument("-c", "--config", default=str(default_config_path()))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker", help="detect/transcribe/select/render loop").set_defaults(fn=cmd_worker)
    sub.add_parser("capture", help="live Twitch capture loop").set_defaults(fn=cmd_capture)
    sub.add_parser("poster", help="platform posting + tracking loop").set_defaults(fn=cmd_poster)
    sub.add_parser("bot", help="Telegram bot, digest, alerts, ops checks").set_defaults(fn=cmd_bot)
    sub.add_parser("check", help="validate config and all tokens").set_defaults(fn=cmd_check)
    sub.add_parser("check-config", help="validate config.yaml only").set_defaults(fn=cmd_check_config)
    tv = sub.add_parser("twitch-vods", help="list a channel's recent past broadcasts (no Twitch keys needed)")
    tv.add_argument("channel")
    tv.add_argument("--limit", type=int, default=10)
    tv.set_defaults(fn=cmd_twitch_vods)
    ar = sub.add_parser("addref", help="draft a style reference from a video (approve it in Telegram)")
    ar.add_argument("video")
    ar.add_argument("--notes", default="")
    ar.set_defaults(fn=cmd_addref)
    ph = sub.add_parser("preview-headline", help="headline over a sample frame, as a PNG")
    ph.add_argument("text")
    ph.add_argument("--frame", default=None, help="image or video to use as the sample frame")
    ph.add_argument("--out", default=None, help="default data/renders/preview/headline.png")
    ph.set_defaults(fn=cmd_preview_headline)
    pc = sub.add_parser("preview-clip", help="render a clip in the current style to data/renders/preview/")
    pc.add_argument("clip_id", type=int)
    pc.add_argument("--new-headline", action="store_true", help="regenerate headline + caption (printed, not saved)")
    pc.add_argument("--save", action="store_true", help="with --new-headline: write them to the clip (unposted only), "
                    "then the worker re-renders it and asks for approval")
    pc.add_argument("--no-render", action="store_true", help="only print the new copy")
    pc.set_defaults(fn=cmd_preview_clip)
    ra = sub.add_parser("reanalyze", help="re-run detection + story selection on a campaign's sources")
    ra.add_argument("--campaign", required=True)
    ra.add_argument("--source", type=int, default=None, help="only this source id")
    ra.add_argument("--full", action="store_true", help="also re-transcribe and re-detect scenes (slow)")
    ra.add_argument("--dry-run", action="store_true")
    ra.set_defaults(fn=cmd_reanalyze)
    rr = sub.add_parser("rerender", help="rebuild unposted clips in the headline/story style")
    rr.add_argument("--campaign", required=True)
    rr.add_argument("--all", action="store_true", help="also rebuild clips already in the headline style")
    rr.add_argument("--dry-run", action="store_true")
    rr.add_argument("--limit", type=int, default=None)
    rr.set_defaults(fn=cmd_rerender)
    b = sub.add_parser("bench", help="time each heavy stage and report peak RSS")
    b.add_argument("--skip-whisper", action="store_true")
    b.add_argument("--seconds", type=int, default=60, help="synthetic source length")
    b.add_argument("--limit-mb", type=float, default=1400.0, help="warn above this peak RSS (worker MemoryMax)")
    b.add_argument("--engine", default="faster_whisper", choices=["faster_whisper", "fake"], help=argparse.SUPPRESS)
    b.set_defaults(fn=cmd_bench)
    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
