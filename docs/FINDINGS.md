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

## 3. Resource estimate (AWS EC2 t4g.small: 2 Graviton2 vCPU, 2 GiB RAM + 4 GiB swap)

The target is now a 2 GiB machine, so memory, not CPU, is the binding constraint. See §6 for how
the code keeps inside it. Run `python -m clipper bench` on the box: it prints the peak RSS of every
stage and warns above 1.4 GiB.

| Work | CPU | Peak RSS | Notes |
|---|---|---|---|
| faster-whisper `base.en` int8, 2 threads, separate process per job | about 6–10× realtime | 400–600 MB (estimate, see §6) | released when the job's process exits |
| ffmpeg render 1080×1920, libx264 veryfast, `-threads 2` | 15–25 fps | **about 405–430 MB measured** (x86; similar on ARM) | 45 s clip ≈ 60–90 s on Graviton2 |
| PySceneDetect (auto-downscale) | decode-bound | **about 136 MB measured** | once per source |
| Worker / bot / capture / poster Python processes, idle | – | **37–53 MB each measured** | |
| Live capture per streamer (streamlink + ffmpeg `-c copy`) | 2–5 % of a core | 80–120 MB | streamlink ring buffer cut to 8 MB |
| `codex exec` call | short burst | 100–250 MB | inside the worker cgroup, never while whisper or a render runs |

* **Worker peak:** one heavy job plus the Python process, about 500–650 MB, under the 1400 M cap.
* **Whole box:** Ubuntu 24.04 with snapd and the SSM agent uses about 250–350 MB. The services at idle add
  about 200 MB, plus capture. A render or whisper job adds about 0.5 GB on top. That fits in 2 GiB,
  with the 4 GiB swap file as a safety margin, not as working memory.
* **CPU credits:**
  * t4g.small earns 24 credits an hour (a 20 % baseline per vCPU) and can bank up to 576.
  * Expected daily use is about 300 credits:
    * 24 renders at about 1.5 min on both vCPUs ≈ 72
    * one 1-hour source (transcription + scene detection) ≈ 40
    * 2 live captures ≈ 150
    * whisper runs on live windows ≈ 10
  * That is below what the instance earns, so bursts are paid from the bank. The default "unlimited"
    mode only bills extra when the 24-hour average is above baseline.
* **Disk:** a 15-minute 720p60 buffer is about 0.6–0.9 GB per streamer (hard cap `live.buffer_max_mb`).
  Use a 30 GB gp3 root volume; the swap file takes 4 GB of it.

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
4. **Instagram:** clipper now uses a Meta **Unified-login** token (system user or user) on
   `graph.facebook.com/{version}/{ig_user_id}/...` (see §7). Reels publishing is a container, then a
   status poll, then `media_publish`. It needs a **professional** account linked to a Facebook Page, plus
   `instagram_content_publish` and `instagram_manage_insights`, and in practice `instagram_basic`,
   `pages_show_list` and `pages_read_engagement`. Media-level `plays` was replaced by **`views`**; the
   code asks for `views` and falls back to `plays`. `follower_demographics` (country split) needs at
   least 100 followers. The older Instagram-Login host (`graph.instagram.com`, 60-day tokens refreshed
   after they are 24 h old) remains as a fallback, used only when the token file says so.
5. **Host:** the target is AWS EC2 **t4g.small** (§3, §6). It costs about $0.0168/h on demand in us-east-1,
   about $12/month, plus gp3 storage and the public IPv4 address. The t4g free trial ended on 31 Dec 2024.
   *Other hosts:* any ARM64 or x86-64 Ubuntu 24.04 machine with at least 2 GiB RAM works. On hosts with
   more RAM you can raise the systemd `MemoryMax` values. Oracle Cloud's Always Free A1 (up to 4 OCPU /
   24 GB) also works, but it reclaims instances that stay idle for 7 days unless the account is
   Pay-As-You-Go.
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

## 6. Low-memory target (2026-11-01): t4g.small, 2 GiB RAM + 4 GiB swap

* **Measured in the sandbox** (x86, ffmpeg 6.1.1, Python 3.12; Graviton2 should be within about 10 %):
  * the render ffmpeg peaks at **405–430 MB**. Adding decoder `-threads 2` saved about 20 MB, and
    lowering `rc-lookahead` made no difference.
  * PySceneDetect: **136 MB**.
  * Idle worker: 49 MB; bot: 37 MB; capture: 49 MB; poster with the Google client: about 53 MB.
* **Whisper** (couldn't be measured here because Hugging Face is blocked from the sandbox): the
  faster-whisper README reports 1,477 MB for `small` int8 with beam 5 on 13 minutes of audio. `base.en`
  is about a third of that size, and clipper uses beam 1 with 10-minute chunks, so I expect
  **400–600 MB**. `bench` measures it.
* **Two problems found and fixed:**
  1. The audio RMS pass loaded a whole source into memory as float64. A 2-hour podcast would have
     needed about 1 GB. It now streams in blocks, so memory stays at a few MB.
  2. faster-whisper decodes the whole audio file into RAM: about 230 MB per hour of 16 kHz audio,
     before the model. Long sources are now transcribed in 10-minute chunks (`transcribe.chunk_s`),
     one model load per job.
* **Isolation:**
  * Whisper runs in a **separate Python process per job**. When the job finishes the process exits, so the
    model and audio buffers go back to the OS. In-process `del` plus `gc.collect()` can't guarantee
    that because of malloc arenas.
  * Whisper, scene detection and renders all take a single **heavy-job lock**: a file lock on
    `data/heavy.lock`, re-entrant within a process. They never overlap, even if `bench` runs while
    the worker is up.
* **systemd (cgroup v2):**
  * `MemoryMax`: worker 1400M, capture 300M, poster 200M, bot 200M. `MemoryHigh` is set about 10 %
    lower, so the kernel starts reclaiming before the hard limit.
  * At the limit the kernel reclaims and swaps that cgroup's pages before it OOM-kills, and
    `Restart=always` brings a killed service back.
  * `MALLOC_ARENA_MAX=2` reduces glibc heap growth in long-running Python processes.
* **Capture at 300M:**
  * One streamer uses about 150–190 MB.
  * Two streamers use about 270–320 MB at peak, while a window is being cut. That's at the limit.
  * Mitigations: streamlink `--ringbuffer-size 8M` and `--stream-segment-threads 1` (config
    `live.ringbuffer_mb`). If journald shows capture being OOM-killed, raise `MemoryMax` for capture
    to 400M or watch one streamer.
* **Poster at 200M:**
  * About 100–150 MB with a **quick** Cloudflare tunnel, because the cloudflared process (about
    30–40 MB) runs inside the poster's cgroup.
  * A named tunnel runs as its own `cloudflared` service and isn't counted.
* **Swap:** `install.sh` creates a 4 GiB `/swapfile` if the box has less than 3.5 GiB of swap, and sets
  `vm.swappiness=10`, so swap is used under pressure, not routinely.

## 7. Instagram via Meta Unified-login / system-user token (2026-11-01)

* **`debug_token`** (`GET graph.facebook.com/{v}/debug_token?input_token=…&access_token={app_id}|{app_secret}`)
  returns `type`, `is_valid`, `app_id`, `expires_at`, `data_access_expires_at` and `scopes`. Meta's reference only
  describes the type as "app or user token". `SYSTEM_USER` and `expires_at: 0` (never expires) are widely seen in
  practice but not documented on that page (**unverified**). clipper accepts `SYSTEM_USER` or `USER` and treats
  `expires_at == 0` as non-expiring: no refresh job, no expiry alert.
* **Finding the IG account id:**
  * The documented route is `GET /me/accounts?fields=instagram_business_account{id,username}`, which needs
    `pages_show_list` and the Page assigned to the system user.
  * **`me/instagram_accounts` is not documented anywhere I could find.** It's tried second as you asked, and an
    error there is tolerated.
  * Third fallback: the documented Business-scoped edge, `me/businesses`, then `{business-id}/instagram_accounts`.
    Ids from that edge may be ad-account Instagram ids, not IG User ids (**unverified**).
  * If nothing matches, the CLI asks for `--ig-user-id`.
* **Endpoints on graph.facebook.com** (same request and response shapes as the Instagram-Login host):
  `{ig}/media` (REELS, `video_url`), `{container}?fields=status_code`, `{ig}/media_publish`,
  `{ig}/content_publishing_limit`, `{media}/insights?metric=views` and
  `{ig}/insights?metric=follower_demographics&breakdown=country`. `GET /me` on this host returns the (system)
  user, not the IG account, so the username comes from `GET /{ig_user_id}?fields=username`.
* **App credentials:** `debug_token` needs the Meta app's id and secret (`META_APP_ID` / `META_APP_SECRET`). That's
  the Facebook app id, which differs from the separate "Instagram app ID" used by Instagram Login.
  `IG_APP_ID` / `IG_APP_SECRET` are accepted as a fallback.
* **Redirect URL:** Meta requires valid OAuth redirect URIs to be HTTPS on a real domain. `localhost` is
  rejected, so the README uses your tunnel hostname.
* **Expiry handling:**
  * A system-user token set to "Never" reports `expires_at` 0.
  * A user token typically lasts about 60 days, and its `data_access_expires_at` about 90 days.
  * clipper alerts 7 days before `expires_at`. At expiry the API returns error 190, which pauses the Instagram queue.

## 8. Submission window: availability mode, immediate pings, pacing (2026-11-01)

* **The 30-minute rule isn't a general Whop rule.** I couldn't find it in Whop's Content Rewards docs. The only
  published source is one campaign's creator guidelines (TripRank: "Submit your post link within 30 min of
  posting"). General clipping guides only say "submit immediately". So the deadline is per campaign
  (`campaign.submit_deadline_min`, default 30), and other campaigns can set a longer value.
* **US posting windows rarely overlap Cairo waking hours.** Cairo is ET + 7 h for most of the year, and ET + 6 h
  in the few weeks when only one of the two countries is on DST.
  * ET 11:00–14:00 is Cairo **18:00–21:00** (17:00–20:00 at +6). This is the only overlap with normal waking hours.
  * ET 18:00–23:00 is Cairo **01:00–06:00**, which falls inside the default quiet hours.
  * Behaviour: inside an availability window, clipper waits for ET-window minutes if any are still ahead in that
    window, and posts in them. If the whole window falls outside the ET windows, it posts anyway ("off-peak"),
    because otherwise an 11:00 Cairo window would never post. `posting.strict_us_windows: true` turns this
    fallback off.
* **Unaudited YouTube adds a manual step to the 30 minutes.** A private upload isn't live until you make it public
  in Studio. clipper therefore starts the deadline at **go-live** (Done tap or auto-detect, `public_at`), not at
  upload. While a window is open, the auto-detect poll runs every 5 minutes (1 quota unit per call) instead of
  every 30. I couldn't confirm whether YouTube's own `publishedAt` for a private→public video is the upload time
  or the go-live time (**unverified**). If campaigns read that field, make videos public quickly.
* **TikTok's go-live time is unknown to clipper**, because you post manually. TikTok handoffs get the 25-minute
  reminder, but are **not** auto-expired: there's no reliable post time to measure from.
* **Pacing with the existing per-platform gap:** the 20-minute global pace is added on top of
  `posting.min_gap_minutes` (90 per platform). In a 1-hour window you'll get at most one YouTube and one Instagram
  post, plus TikToks, about 20 minutes apart. Lower `min_gap_minutes` if you want more per window.
* **Don't start a post right before the window closes:** a post is only started if at least
  `posting.min_window_left_min` (15) minutes of the window remain. Instagram can spend up to 5 minutes processing
  before it goes live.
* **The ready queue grows while you're unavailable.** Renders stay on disk until they're posted (hygiene only
  deletes after posts are final). Outside quiet hours, the bot sends at most one "N clips ready" message every
  3 hours, with the Available buttons.
* **"Queue stuck" alerts** now only count time when an availability window was open. Waiting while you're away
  is expected.

## 9. Keyless Twitch (no developer app) (2026-11-02)

* **Live check via `streamlink --json https://www.twitch.tv/<channel>`** (checked against the installed streamlink 8.6.3 source):
  * **Live:** prints `{"plugin": "twitch", "metadata": {id, author, category, title}, "streams": {...}}` and exits 0.
  * **Offline:** the Twitch plugin gets an empty access token and raises `NoStreamsError`. The CLI then prints
    `{"error": "No playable streams found on this URL: …"}` and exits 1.
  * **A channel that doesn't exist takes the same path,** so it's indistinguishable from offline. A typo in a
    streamer name would look like "offline forever". `python -m clipper check` therefore confirms each channel
    exists with a one-item yt-dlp VOD lookup (yt-dlp reports a missing user explicitly).
  * **Real failures** (network, Twitch API errors, `PluginError`, timeouts) produce other error text. clipper treats
    them as errors, not "offline": it backs off from 90 s, doubling up to 5 min, and alerts after 30 minutes of
    continuous failure.
  * Both streamlink and yt-dlp use Twitch's public web client id, not your keys. They can break when Twitch changes
    its web API; keeping streamlink and yt-dlp updated (`pip install -U`) is the fix. Recording already depended on
    streamlink, so this adds no new kind of dependency.
* **Cost on the 2 GiB box:** each check starts a short-lived Python process: about 1 s of CPU and 40–50 MB RSS,
  counted in the capture service's 300M limit.
  * Checks for different channels run one at a time in a background thread, so a slow check never stalls spike
    detection or chat processing.
  * A channel that is live, whose recorder is running and producing segments, is **not polled at all**: the
    segments prove it's live. That avoids an extra streamlink process next to the recorder at the moment memory is
    tightest.
  * When the recorder dies, the channel is re-checked immediately to decide between "stream ended" and "reconnect".
* **Helix stays preferred** when `TWITCH_CLIENT_ID`/`SECRET` are set: one request covers every channel. If the keys
  stop working at runtime (auth error), clipper alerts and **falls back to keyless mode for an hour** before trying
  Helix again, instead of stopping capture.
* **VODs:** `yt-dlp --flat-playlist -J "https://www.twitch.tv/<channel>/videos?filter=archives&sort=time"` lists
  past broadcasts (`v<id>`, URL, title, duration, views) with no keys. With keys, Helix `users` then
  `videos?type=archive` is used instead. **No current clipper feature consumes VODs** (live mode works from the live
  buffer), so this is a helper plus `python -m clipper twitch-vods <channel>`, ready for a future feature and used
  by `check` to validate channel names.
* **Chat:** anonymous IRC (`justinfan…`) never needed keys, and that's unchanged.

## 10. Performance analytics + feedback loop (2026-11-02)

* **Instagram metric names** (media insights on graph.facebook.com):
  * `plays`, `clips_replays_count`, `ig_reels_aggregated_all_plays_count` and `impressions` were deprecated in v22
    and for all versions on 21 Apr 2025. **`views`** replaces them.
  * clipper asks for `views, reach, likes, comments, shares, saved, ig_reels_avg_watch_time`. The save metric is
    called **`saved`**, not "saves". `ig_reels_avg_watch_time` is in **milliseconds**.
  * I couldn't confirm the current status of `ig_reels_avg_watch_time` from Meta's page (it was cut off), so names are
    **validated on the first call**: if Meta rejects the list (error code 100 naming a metric), each name is probed
    once on its own, unsupported ones are logged and remembered, and collection continues with the rest.
* **YouTube:**
  * The Data API (`videos.list part=statistics`, 1 quota unit per 50 videos) gives near-real-time views, likes and
    comments. Shares, `averageViewDuration` and `averageViewPercentage` exist only in the **Analytics API**
    (`dimensions=video`, `filters=video==id1,id2,…`). Analytics data typically **lags by about 1–3 days** (stated in
    YouTube's docs; I couldn't find the exact figure in this round).
  * So **24-hour views always come from the Data API**. Retention and shares fill in when Analytics has them; the
    first few snapshots of a Short won't have them.
  * **Shorts views changed on 31 Mar 2025:** every start or replay now counts, and the old definition lives on as
    "engaged views" (Analytics Advanced mode). Campaigns pay on the public count, so clipper scores on `views`.
    Shorts and Reels counts aren't comparable, which is why scores are relative **within a platform**.
* **"Views at 24 h / 72 h":** snapshots are every 6 h, so they never land exactly on 24 h. clipper interpolates
  linearly between the snapshots around that age, counting from go-live. A post isn't scored until it has a
  snapshot at or after 24 h.
* **Score (0–100, per platform):** each part is the post's **percentile** among that platform's scored posts:
  * views at 24 h ÷ the account median at 24 h (weight 0.3)
  * views at 72 h ÷ the median at 72 h (0.3)
  * engagement rate, (likes + comments + shares + saves) ÷ views (0.2)
  * retention, average watch time ÷ clip length (0.2)

  Missing parts are dropped and the weights re-normalised. Percentiles keep one viral outlier from dominating, and
  make Shorts and Reels comparable in the cross-platform breakdowns. Top 20 % = winner, bottom 20 % = loser, once a
  platform has at least 5 scored posts.
* **What the feedback loop can actually change** (campaign rules are always applied after it, and every change is
  written to an `adaptations` table and the log):
  * **Edit style:** used by file-mode variant generation. Live clips are always `standard`, so the loop doesn't
    touch them. Each pick is 80 % weighted by past score and 20 % uniformly random, only among the styles the
    campaign allows.
  * **Posting slot:** inside an open availability window, clipper may wait for a later ET hour that has scored
    better (at least 5 posts, at least 5 points better). 20 % of decisions post right away to keep exploring.
    **Weekday can't be chosen**, because a window is one day, so weekday is reported but not adapted.
  * **Clip length:** the best length bucket (≥ 5 posts) sets a target, clamped to the campaign's min_s/max_s. It's
    used by variant generation, the heuristic selector, and as a hint in the LLM prompt.
  * **LLM prompt:** the top 5 winners' hook, caption and style as examples, plus the bottom 3 as "avoid". Output
    validation still enforces the campaign's hook length, tags, required text and banned words.
  * The loop activates when a platform has **≥ 20 scored posts** (`analytics.adapt`, `analytics.min_posts_per_platform`).
    Only active platforms' scores are used.
* **Rate limits:** Instagram's Graph API limit for business-use apps scales with the account's impressions, so a new,
  small account gets a small quota. clipper makes **one insights call per post per cycle** (all metrics together),
  goes daily after day 7 and stops at day 30. On an error or rate limit that platform backs off (1 h, doubling, up
  to 24 h) and retries the next cycle. Collection runs in a background thread in the poster, so it **never delays
  posting**.
* **Removed posts:**
  * YouTube: the video id disappears from `videos.list`, or `uploadStatus` is `deleted`/`rejected`.
  * Instagram: error 100 / "does not exist".
  * Either way the post is marked `removed_at`, excluded from scoring and further collection, and you get one alert.
* **TikTok** posts are manual, so they're counted as **untracked** in reports and get no score.

## 11. faster-whisper vs PyAV 19 (2026-11-02)

* **Reproduced:** faster-whisper 1.2.1's `decode_audio()` calls `av.open(..., metadata_errors="ignore")`. PyAV 19.0.2
  no longer accepts that keyword, so every transcription fails with
  `TypeError: open() got an unexpected keyword argument 'metadata_errors'`. With av 18.1.0 the same call decodes
  (checked in the sandbox: a 2 s, 16 kHz wav decodes to 32,000 float32 samples).
* **ARM64:** PyPI has `av-18.1.0-cp311-abi3-manylinux_2_28_aarch64.whl`. It's abi3, so it covers Python 3.12, and
  manylinux_2_28 needs glibc ≥ 2.28, which Ubuntu 24.04 (2.39) has. There's no compiler step.
* **Fixes:**
  1. `requirements.txt` pins **`av>=18,<19`**.
  2. Belt and braces: clipper always hands faster-whisper the 16 kHz mono 16-bit wav it extracted with ffmpeg as a
     **numpy array** (read with the stdlib `wave` module), so `av.open` is never called on our path and a future
     PyAV API change can't break transcription. Any other format still goes through faster-whisper's own decoder.
  3. `python -m clipper check` reports the installed av version against the pin. It also runs a **whisper smoke
     test**: 2 s of generated tone through the real worker path (the subprocess whisper job). A tone produces no
     words; the test checks that model load, decode and inference complete.

## 12. Production fixes, "headline" style, story editing, style KB (2026-11-03)

**Phase 1 (production bugs)**
* **Stale sources:** rows from config entries that were removed were still `pending`/`downloading`, so the worker
  kept resuming an old Twitch VOD. On every config (re)load, rows whose `uri` is no longer in the config become
  `removed` and are never picked up again. If the uri reappears, the row is reactivated.
* **Local sources** were already read in place (no copy). Kept, and now covered by a test.
* **yt-dlp:** `bv*[height<=1080]+ba/b[height<=1080]` already allows any fps. `--download-sections "*0-<max>"` for
  `source.max_duration`. The disk check uses yt-dlp's `--dump-json` size estimate (`filesize` /
  `filesize_approx`, or bitrate × duration). It aborts and alerts when free space < 2 × estimate or < 5 GB.
* **Graceful stop:**
  * systemd sends SIGTERM to the whole cgroup (`KillMode=mixed` sends it to the main process only). Child processes
    (yt-dlp, ffmpeg, the whisper job) must be killed by the worker.
  * Every long subprocess is now tracked. SIGTERM terminates them, waits up to 5 s, then kills.
  * The interrupted row is put back to its resumable state. yt-dlp resumes from its `.part` file with `--continue`.
  * `TimeoutStopSec=15`.
* **Heartbeats:** a background thread reports `{stage, progress %, detail}` every 30 s during analyze, transcribe
  and render. ffmpeg progress comes from `-progress pipe:1`; analysis progress from the step count.
  * `/status` shows the stage and progress.
  * The "service has not reported" alert now fires only when the heartbeat is older than 15 min **and** the
    worker's process isn't busy (no heavy job running).
* **Tool paths:** systemd's PATH already starts with `.venv/bin`, but interactive shells and `cron` don't. Binaries
  are now resolved from the venv's own `bin/` first (`sys.executable`'s directory), and `install.sh` symlinks
  streamlink and yt-dlp into `/usr/local/bin`.

**Phase 2 (render/story)**
* **Pillow 13** has raqm + FriBiDi built in (checked in the sandbox), which handles ZWJ emoji sequences such as ❤️‍🩹.
  The aarch64 wheel exists (manylinux_2_28). raqm loads FriBiDi at runtime, so `install.sh` installs `libfribidi0`
  and `libraqm0`.
* **Noto Color Emoji is a bitmap font with one strike at 109 px.** Pillow can only render it at size 109 with
  `embedded_color=True`, so emoji runs are drawn at 109 px and scaled to the line height. Pillow doesn't fall back
  between fonts, so the headline is split into text and emoji runs, each drawn with its own font.
* **TikTok Sans** is OFL (released July 2025): Google Fonts / github.com/tiktok/TikTokSans, variable axes incl.
  `wght`. `install.sh` fetches the variable TTF from the google/fonts repo, and SemiBold is set with
  `set_variation_by_axes`. If the download fails it falls back to **Inter SemiBold** (`fonts-inter`, Ubuntu
  universe). The sandbox has Inter + Noto Color Emoji, so tests render with Inter.
* **Face detection:** OpenCV 5 (installed via scenedetect) **no longer ships the Haar cascades**. The built-in
  `cv2.FaceDetectorYN` (YuNet) needs a ~230 kB ONNX model, which `install.sh` downloads to `data/models/`.
  Without it, reaction zooms are centred. Runs on one frame per reaction segment, under the heavy-job lock.
  * The model lives in Git LFS: `raw.githubusercontent.com` returns a 131-byte **pointer file**, which OpenCV
    rejects ("Failed to parse ONNX model"). `install.sh` downloads from `media.githubusercontent.com` and checks
    the sha256 from the pointer; `faces.model_path` ignores files under 10 kB. Verified with OpenCV 5.0.0.
* **Live windows stay −40 s/+20 s.** A 3-min live window would triple per-spike whisper time and disk on the 2 GB box;
  60 s already holds setup → payoff for chat spikes. Raise `live.pre_s` if streams need longer setups.
* **`captions: off` in YAML is the boolean `false`**, so the config accepts booleans (`off`/`false` → off,
  `on`/`true` → words).
* **Cost of the new encode on t4g.small:**
  * crf 18 / preset medium is about 2–3× slower than veryfast, roughly 2–3 min for a 25 s 1080×1920 clip.
  * Lookahead adds about 100–200 MB, still under the worker's 1400M.
  * Gaussian blur at σ 40 over full 1080×1920 is expensive on 2 cores, so the background is blurred at quarter
    resolution (σ 10 ≈ σ 40 at full size) and scaled back up. That looks the same at a fraction of the cost.
* **Captions (opt-in):** re-transcribing the *final* clip with `small.en`. small int8 is about 0.5–0.9 GB for a 25 s
  clip with beam 1 and 2 threads (whisper job process, heavy lock). To avoid rendering twice, the concatenated
  final audio is built first (cheap, audio only) and transcribed; the result is the exact final timeline, then
  the video is rendered once. Source-chunk timestamps are never reused.
* **Segment edits:** each segment is a separate `-ss/-t` input (fast seek, no decoding of unused footage). Audio
  uses a real 2-frame `acrossfade`: each segment's audio is padded by half the fade on inner edges, so the total
  length still equals the video length.

**Phase 3 (knowledge base, captions, approval)**
* **`codex exec --image/-i <file>`** attaches images to the first message (OpenAI CLI reference). `addref` passes
  the keyframe strip that way, and falls back to text-only if the installed CLI rejects the flag.
* **Telegram bots can download at most 20 MB per file** (`getFile`). A forwarded video over 20 MB can't be fetched
  by `/addref`; the bot says so and suggests `python -m clipper addref` on the server.
* **Runtime refs:** the repo's `style_refs/style_refs.yaml` stays read-only on the server, so `git pull` never
  conflicts. Drafts, approved additions and auto-added own posts go to `data/refs/refs_local.yaml`, and the loader
  merges both files. The cap is 30 refs; only `source: own` refs are dropped to stay under it, never manual ones.
* **Tesseract:** `tesseract-ocr` (apt) for OCR of the headline region. Verified with tesseract 5.3.4 on a clipper
  render: it reads the headline text (emoji come out as noise, which the LLM draft cleans up).
* **`--image` placement:** clap's `--image <FILE>...` takes several values, so a following `-` (the stdin prompt)
  could be read as an image. clipper passes `--image=<file>` right after `exec`; if an older CLI rejects the flag,
  the call is repeated text-only.
* **Approval** is stored on the clip (`owner_state`: pending/approved/rejected/regen); posts are only inserted when
  you approve, so the poster needs no changes. "New headline" runs in the worker (the bot never calls the LLM).
* **Music:** clipper adds no music (`style_defaults.music: none`). `story_render.music_mix_filter` is the only way a
  future music bed could be mixed, and it always puts the bed at least 18 dB under the original audio.
* **Interpretations** (call out if wrong):
  * `max_reposts` = how many clips may be made from the same source moment (overlapping range) per campaign.
    Default 1, so style variants of one moment no longer stack up.
  * Story total length = 15–25 s intersected with the campaign's min/max. If they don't intersect, the campaign
    wins.
  * "Never invent names": every Title-case word in the headline (including the first, where names usually sit)
    must appear in `campaign.people`, in the transcript, the streamer's channel name (live), or a small common-word
    allowlist. Quote headlines are exempt (they repeat what was said).


## 13. Story fallback, reanalyze, long-VOD density (2026-11-04)

Diagnosis of the first `rerender` (1 of 4 rebuilt) and of a 3 h VOD giving 5 clips:
* **Title Case headlines were rejected as invented names.** Every capitalised word had to be in `people`, the
  transcript or a short list, so "Marlon Gets Scared By Flying Water Bottle" failed on "Gets", "By", "Flying". Fixed
  by asking for sentence case and by lowercasing ordinary words in Title Case headlines. A word is ordinary when the
  system word list (`wamerican`, `/usr/share/dict/american-english`) has it in lowercase and *not* as a proper noun,
  so Lacy, Will or Mark keep their capital and are still checked as names. Common function words ("It") override
  the proper-noun entry.
* **Segment totals:** LLMs add segment lengths badly, and a total 0.3 s outside 15–25 s dropped the candidate. Small
  slips are now repaired (trim the setup and middles, never the payoff; grow at most 2 s past the payoff, 3 s before
  the setup, 2 s per gap). Bigger misses are not "repaired" into footage the selector never chose.
* **"No valid story" also covered caption failures** (disclosure line, mentions, hashtags). Failures are now
  categorised (story / headline / caption) and logged per candidate in full.
* **Fallback order:** a valid story whose words broke a rule keeps its cuts with a rule-following headline/caption;
  otherwise one continuous 15–25 s piece (ending on the selector's payoff, else the stretch with the most speech
  around the peak). In normal selection an explicit `keep: false` is still a drop; in `rerender` the clip already
  exists, so it falls back too.
* **The daily quota dropped candidates forever.** The prompt said "keep at most remaining_today" and `enforce_quota`
  marked the rest `dropped`; dropped moments were then never re-proposed. Quota overflow is now `deferred` (stays
  `ready` for another day) and the prompt only asks for quality. Moments the selector itself dropped stay blocked,
  so the daily top-up doesn't pay for the same LLM verdict again; `reanalyze` frees them.
* **Candidate count was capped at `max_variants` (12)** regardless of length. Headline campaigns now target
  ceil(duration / `candidate_every_min`) (8 min: 23 for 3 h). Each 8-minute stretch first gets its best moment,
  dead stretches (no words nearby and below-average signal) are skipped, and the rest of the budget goes to the
  strongest moments overall.
* **Funnel order:** the gate runs before render, so the logged funnel is detected → selected → gated → rendered.
* **Queue purge:** renders made before `render_style` existed (v5) are all pre-headline, so a NULL style counts as
  old only when the campaign now uses headline. Discarded queue rows are kept (status `discarded`) and revived by
  `approval.queue_posts` (upsert), because `posts` is UNIQUE(clip_id, platform).
* **`reanalyze` and the running worker:** the CLI builds a Worker with `startup=False` so it doesn't run the
  service's crash recovery (which would reset in-flight renders/downloads). New candidates are created as `hold`,
  so the worker's own selection never picks them while the CLI is selecting. Clips mid-render are left alone.
* **Hygiene:** `discarded` counts as a final post state; clips waiting for approval keep their render file.


## 14. Round 4: headline look, voice, transitions/music, manual edit (2026-11-05)

**Phase 1 (headline look + voice)**
* The "chip" look came from one rounded rectangle per line (14x8 px padding, no overlap): every line had four
  corners and notches at the joins. The block is now one mask: per-line rects padded 24/10 px with 1.12x line
  height (so neighbours overlap), then a morphological close (rounds concave joins) and open (rounds outer corners)
  with a radius-20 disc in OpenCV (already installed for scene detection), drawn at 3x and downsampled.
  OpenCV treats the image border as "on" when eroding, so the mask is padded by the radius first (otherwise the top
  and bottom edges come out flat).
* TikTok Sans weight: verified in the sandbox that `set_variation_by_axes` applies (SemiBold ink is 1.84x the
  default Light instance). The worker now logs the font file, the weight and that ink ratio once per process, and
  warns if a weight >= 500 doesn't make the text heavier.
* 66 px is +27 % over the old 52 px (the brief's "~60 %" would be ~83 px); 66 px was chosen and is configurable.
  A 22-character line is ~720-740 px wide at 66 px.
* ref2's real headline has a 24-character line, so `max_chars: 22` is the target for line breaks and only lines over
  ~26 characters fail the "too long" rule.
* Captions: required text, mentions, the disclosure line and required hashtags are appended by code (they used to be
  validated and the caption dropped when the LLM forgot them). Hashtags over `max_extra_hashtags` are trimmed.
* Self-check: one extra LLM call per batch rates every kept story's headline and caption; under 7/10 is regenerated
  once with the reason, and the rewrite is kept only if it passes every rule. A failed rating call never loses the
  selection.

**Phase 1 follow-up: plain style (new default)**
* Plain text breaks by pixel width, not characters: at 54 px TikTok Sans a 1000 px line (1080 - 2 x 40) holds ~40
  characters, so "Lacy lost it when Speed showed up as Luffy 😭" (~1080 px) is 2 lines; the box style's 22-character
  breaking would have made it 3.
* Style defaults resolve through `HeadlineCfg.effective()` (plain 54 px / 1.15 / black, box 66 px / 1.12 / blur), so
  `style: box` alone restores the box look including its blurred fill.
* `background: black` uses ffmpeg `pad` around the scaled video instead of split + blur + overlay: cheaper renders.
  White plain text has no stroke, so `plain` + `blur` darkens the fill 45 % instead of 15 %.
* Bug fixed: "Would you say that's fair?" was rejected because the first word was read as an invented name. A
  capitalised first word that is an ordinary English word (wamerican) is no longer checked as a name.
* `render_style` now records the headline style (`headline/plain`, `headline/box`); legacy `headline` renders are
  box-era, so `rerender` / the queue purge treat them as old style once plain is the default.
* Ending trim: last activity = later of the last word end and the last loud audio frame. A motion probe (grey
  160 px, 10 fps, only the last <= 1.5 s) finds the last movement; on IRL walking footage the crowd keeps moving,
  so there the speech/audio rule does the work. Silent facial reactions longer than 1.5 s can be cut short.
