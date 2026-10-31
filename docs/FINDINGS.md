# Pre-implementation findings

Research done before writing code (2026-10-31). Where something could not be verified from
primary sources it is marked **unverified** and the code avoids depending on it.

## 1. `codex exec` headless with a ChatGPT login on ARM64

* **Binary:** OpenAI ships `codex` for `aarch64-unknown-linux-musl` (GitHub release tarball
  `codex-aarch64-unknown-linux-musl.tar.gz`, also inside the `@openai/codex` npm package).
  The musl build is static, so it runs on Ubuntu 24.04 ARM with no extra libraries.
  `install.sh` installs it from the release tarball into `/usr/local/bin/codex`.
* **Login on a headless box:** you can do it either of two ways:
  1. `codex login --device-auth`. This is a device-code flow and is in beta. You first have to
     turn on device-code login in ChatGPT → Settings → Security (a workspace admin has to allow it
     for Team/Enterprise accounts). If the server doesn't allow it, the CLI falls back to the
     browser flow, which a server can't complete.
  2. **The reliable way:** run `codex login` on your laptop, then copy `~/.codex/auth.json` to the
     server user's `~/.codex/auth.json` (chmod 600). The file isn't tied to a host. The CLI
     refreshes the tokens inside it by itself.
* **Non-interactive call used by `clipper`:**
  `codex exec --skip-git-repo-check --sandbox read-only --output-schema schema.json -o out.json -`
  with the prompt on stdin. `exec` runs in a read-only sandbox by default. `--output-schema`
  makes the final message JSON that matches the schema, `-o` writes only that final message to a file,
  and `--skip-git-repo-check` is required because we run it from an empty temp dir.
  The flags can be changed in config (`llm.codex.extra_args`, `llm.codex.use_output_schema`)
  in case a later CLI version renames them.
* **Caveats:**
  * Usage counts against your ChatGPT plan's Codex limits (rolling windows). Our load is one call
    every 30 minutes at most, about 48 a day, which is small, but a limit or an expired login shows up
    as a non-zero exit. `clipper` treats that as an LLM failure: it retries once, falls back to the
    heuristic selector for that batch, and sends a Telegram alert.
  * `CODEX_API_KEY` (API-key auth) is the documented way for `exec` in CI. We use the ChatGPT login
    as you asked. If the login keeps expiring, switch to `anthropic_api` or set an API key.
  * Nothing in the docs says device auth behaves differently on arm64 (**unverified**, but nothing
    platform-specific is involved).

## 2. Does Content Rewards have an official API for listing or submitting?

* **No public creator-side API for Content Rewards was found.** Whop's Content Rewards docs only
  describe the dashboard workflow: a creator posts, submits the post URL, the campaign owner
  approves or rejects it, and payment follows views after approval.
* Whop does have a **beta "Bounty Submissions" API** (`POST /api/v1/bounty_submissions`) that
  needs a *user* credential. Bounties are a different product, and nothing says it covers Content
  Rewards. (docs.whop.com could not be reached from the build sandbox, so this comes from search
  snippets: **unverified**.)
* The "Whop content rewards" scrapers on Apify are third-party scrapers, which the brief rules out.
* **Decision:** submission stays manual. After each publish, the bot sends the campaign URL and the
  post URL with a **Submitted** button. Nothing in this repo talks to Whop.

## 3. Resource estimate (Ampere A1, 2 OCPU = 2 Neoverse-N1 cores, 12 GB RAM)

These are estimates. Run `python -m clipper bench` on the box to measure the real numbers.

| Work | CPU | RAM | Notes |
|---|---|---|---|
| faster-whisper `base.en` int8, 2 threads | about 6–10× realtime | 350–600 MB while loaded | 60 s live window ≈ 6–10 s; 1 h podcast ≈ 6–10 min (once per source) |
| ffmpeg render 1080×1920, libx264 veryfast, `-threads 2` | 15–25 fps with blur/ASS/loudnorm | 300–600 MB | 45 s clip ≈ 60–90 s wall |
| PySceneDetect (auto-downscale) | decode-bound, about 150–250 fps | about 300 MB | 1 h 1080p30 source ≈ 7–12 min, once per source |
| Live capture per streamer (streamlink + ffmpeg `-c copy`) | 2–5 % of a core | 100–150 MB | plus about 1 s of ffmpeg every 10 s for audio RMS |
| IRC chat + spike detector | negligible | < 50 MB | |
| `codex exec` call | short burst | 100–250 MB | every 30 min |

* **Peak RAM** with renders, transcription and LLM calls serialised in one worker, plus 2 live
  captures: **about 2–3 GB of 12 GB**.
* **Throughput ceiling:** about 30–40 clips per hour if the worker is busy all the time. Real demand
  with 2 campaigns at `max_clips_per_day` ≤ 12 is about 24 renders a day, which is under one CPU-hour.
  The worker runs at `Nice=10` so live capture always wins when they compete.
* **Disk:** a 15-minute buffer of a 720p60 Twitch stream is about 0.6–0.9 GB per streamer, with a hard
  cap set by `live.buffer_max_mb`. The free tier gives 200 GB of block volume in total, and the default
  boot volume (about 47 GB) is enough if rendered files are cleaned after 7 days.

## 4. Other findings that affect production use (read these)

1. **YouTube: uploads from unverified API projects are forced to private.** Videos uploaded with
   `videos.insert` from an API project created after 28 July 2020 that hasn't passed the YouTube
   API Services audit stay *private* whatever `privacyStatus` you send. `clipper` handles this with
   `platforms.youtube.audited: false` (the default): it uploads private on purpose, sends you a
   Telegram "Make public" message with the YouTube Studio link and a **Done** button, and only then
   sends the Whop submission message. Set `audited: true` once the audit passes.
2. **YouTube: OAuth apps in "Testing" status get refresh tokens that expire after 7 days.** Set the
   OAuth consent screen to **In production**. You'll see an "unverified app" warning for your own
   account, which is fine for personal use.
3. **YouTube quota:** the default is 10,000 units a day. Since **December 2025** a video upload
   (`videos.insert`) costs about **100 units** (it was about 1,600 before), so quota is no longer what
   limits you to 6 uploads a day; the posting cap is. `videos.list` costs 1 unit. The costs are
   config values (`platforms.youtube.upload_cost_units`, `list_cost_units`, `daily_quota_units`) and a
   quota guard tracks spending per Pacific-time day. See §5.
4. **Instagram:** the Reels publishing flow (container, then status poll, then `media_publish`) needs a
   **professional** (Business or Creator) account and the scopes `instagram_business_basic`,
   `instagram_business_content_publish` and `instagram_business_manage_insights`. Long-lived
   tokens last 60 days and can only be refreshed after they are at least 24 hours old.
   Media-level `plays` was replaced by **`views`**. The code asks for `views` and falls back to `plays`.
   `follower_demographics` (country split) needs at least 100 followers.
5. **Oracle Always Free reclaims idle instances:** if the 95th-percentile CPU, network and (on A1)
   memory use all stay under 20 % for 7 days, Oracle may stop the instance. This pipeline is often
   idle, so **upgrade the tenancy to Pay-As-You-Go**. Always-Free resources stay free and
   reclamation stops. The alternative is to accept the risk.
6. **Target OS is Ubuntu 24.04 LTS (ARM64).** It ships Python 3.12 (system `python3`) and ffmpeg 6.1.1
   with libass, so `install.sh` uses only the Ubuntu archive (no PPAs). Tests run on 3.12, and the
   development ffmpeg is 6.1.1, the same as the target.
7. **Telegram bots can upload at most 50 MB.** Renders are bitrate-capped (`render.max_file_mb`,
   45 MB by default) so the TikTok handoff always fits.
8. **Twitch:** the Helix `GET /streams` call needs an app access token (client-credentials) from a
   registered Twitch app. Chat is read anonymously over IRC as `justinfan<random>`, which needs
   no token. Recent streamlink versions filter out ad segments, which leaves gaps in time. The window
   extractor measures how much of the window it actually has and drops windows with less than 80 %.

## 5. Second round (2026-10-31): Ubuntu 24.04, unaudited YouTube, quota, LLM chain

* **Ubuntu 24.04 (noble):** the `ffmpeg` package is 7:6.1.1-3ubuntu5 (arm64 build available) and the
  default `python3` is 3.12. Every wheel `clipper` needs has cp312 aarch64 builds (ctranslate2 for
  faster-whisper, opencv-python-headless, PyAV, numpy). `python3 -m venv` needs `python3-venv`.
  PEP 668 blocks `pip install` into the system Python, which doesn't matter because everything goes
  into `.venv`.
* **YouTube upload cost:** Google's API revision history records a change "from approximately 1600
  units to approximately 100 units" for a video upload (dated 4 Dec 2025 by secondary sources).
  Some 2026 sources say uploads were later moved to their own per-method quota bucket (1 unit each,
  about 100 uploads a day). I couldn't confirm that from Google's own page, so the default stays at
  100 and the value is configurable. If Google's Quota Calculator shows a different number, change
  `upload_cost_units`.
* **Unaudited YouTube projects:** see §4.1. Studio edit link format: `https://studio.youtube.com/video/<id>/edit`.
  The poster also checks `privacyStatus` with `videos.list` every 30 minutes (1 unit) and promotes a
  post automatically if you made it public without tapping Done.
* **Which login `codex` used:** `codex login status` prints `Logged in using ChatGPT` for a cached
  ChatGPT login, `Logged in using an API key - sk-…` for a cached key, and `Not logged in`
  otherwise. An env-var key (`OPENAI_API_KEY` / `CODEX_API_KEY`) doesn't show up there, but `exec`
  would use it. So `clipper` **removes those variables from codex's environment on every call**,
  forcing the ChatGPT login. `python -m clipper check` runs a real `codex exec` smoke test with them
  removed and reports the login mode. It falls back to reading `auth.json` (`tokens` present and no
  `OPENAI_API_KEY`) if the status wording changes. These output strings come from third-party docs
  and source code, not OpenAI's own docs (**unverified wording**). The check fails unless the mode
  is `chatgpt`.
* **LLM chain:** the default is `codex_exec → heuristic`. `anthropic_api` runs only when it is listed
  in `llm.chain`, `llm.anthropic.enabled: true` **and** `ANTHROPIC_API_KEY` is set. It is never in
  the default chain.
