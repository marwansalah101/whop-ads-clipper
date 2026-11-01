# clipper

An automated clipping pipeline for paid clipping campaigns (Whop Content Rewards). It turns
campaign-approved footage and live Twitch streams into captioned 9:16 clips. It posts them to
**YouTube Shorts** and **Instagram Reels**, and hands **TikTok** clips to you on Telegram. After each
post it asks you to submit the post on Whop (submission stays manual on purpose; see
[docs/FINDINGS.md](docs/FINDINGS.md)).

It runs 24/7 on an **AWS EC2 t4g.small** (ARM64 Graviton2, 2 vCPU, 2 GiB RAM + 4 GiB swap, Ubuntu 24.04 LTS).

```
          ┌──────────── capture ────────────┐        ┌──────────── worker ─────────────┐
 Twitch → │ Helix poll · streamlink→ffmpeg  │        │ download once · scenes/RMS/     │
          │ 10s .ts ring buffer · IRC chat  │──cand─▶│ transcript → variants · whisper │
          │ z-score spikes → −40s/+20s cut  │        │ batch select (codex/claude/     │
          └─────────────────────────────────┘        │ heuristic) → gate+dedupe →      │
 file URL/folder ─────────────────────────────────▶  │ ffmpeg 1080x1920 render         │
                                                     └──────────────┬──────────────────┘
                                                                    │ queued posts
          ┌──────────── bot ────────────────┐        ┌──────────── poster ─────────────┐
 you ◀──▶ │ Telegram: handoffs, Submitted   │◀─outbox│ ET windows · caps · spacing     │
          │ button, 09:00 digest+summary,   │        │ YouTube resumable upload        │
          │ alerts, ops checks, hygiene     │        │ IG Reels via Cloudflare Tunnel  │
          └─────────────────────────────────┘        │ TikTok → Telegram · tracking 6h │
                     SQLite (WAL) data/clipper.db    └─────────────────────────────────┘
```

Four systemd services (`clipper-capture`, `clipper-worker`, `clipper-poster`, `clipper-bot`) share one SQLite database.
The worker does one heavy job at a time (whisper, scene detection, render) at `Nice=10`, so live capture always gets the CPU when it needs it.

**Memory budget (2 GiB host):**

* Whisper, scene detection and ffmpeg renders share one heavy-job lock (`data/heavy.lock`), so they never overlap.
* Whisper loads `base.en` int8 in a separate process for each job, and that process exits afterwards, so the model's memory is freed.
* Long sources are transcribed in 10-minute chunks.
* Renders use `-threads 2` and run one at a time.
* systemd caps each service:

  | Service | `MemoryMax` |
  |---|---|
  | worker | 1400M |
  | capture | 300M |
  | poster | 200M |
  | bot | 200M |

  All have `Restart=always`.
* `python -m clipper bench` shows the peak RSS of each stage (see §5).

---

## 1. Create the server (AWS EC2 t4g.small)

1. In the AWS console, open **EC2 → Launch instance**:
   * **AMI:** *Ubuntu Server 24.04 LTS*, architecture **64-bit (Arm)**. It ships Python 3.12 and ffmpeg 6.1, so no extra repositories are needed.
   * **Instance type:** **t4g.small** (2 vCPU, 2 GiB).
   * **Key pair:** create or choose one for SSH.
   * **Network:** allow SSH (22) from **your IP only**. No other inbound ports are needed, because Instagram fetches
     videos through an outbound Cloudflare Tunnel.
   * **Storage:** **30 GiB gp3**. This holds the OS, the 4 GiB swap file, the live buffers and 7 days of renders.
2. *(Optional)* **CPU credits.** t4g instances launch in *unlimited* mode. clipper's daily average is under
   the 20 % baseline (see FINDINGS §3), so this normally costs nothing extra. To rule out surplus-credit
   charges entirely and accept slower renders when the credit balance is empty, switch to standard mode:

   ```bash
   aws ec2 modify-instance-credit-specification --instance-credit-specifications "InstanceId=<i-...>,CpuCredits=standard"
   ```

3. Connect:

   ```bash
   ssh -i <key.pem> ubuntu@<public-ip>
   ```

`install.sh` creates a **4 GiB `/swapfile`** and sets `vm.swappiness=10`. Swap is a safety margin for spikes, not working memory.

**Other hosts:** any Ubuntu 24.04 machine with 2 GiB RAM or more works, ARM64 or x86-64 (for example Oracle Cloud's
Always Free A1, a Hetzner CAX11, or a Raspberry Pi 5 with 4/8 GB). On larger hosts you can raise the `MemoryMax`
values in `systemd/clipper-*.service` and re-run `./install.sh`.

## 2. Install

```bash
git clone https://github.com/marwansalah101/whop-ads-clipper.git ~/clipper
```

```bash
cd ~/clipper && ./install.sh
```

`install.sh` installs:

* system Python 3.12 + `python3-venv`
* ffmpeg 6.1 (with libass) and DejaVu fonts, from the Ubuntu archive
* cloudflared and the `codex` CLI (arm64 builds)
* a virtualenv in `.venv` with faster-whisper, streamlink, yt-dlp, PySceneDetect and the Google/Anthropic SDKs
* the `base.en` int8 whisper model, downloaded ahead of time
* the systemd units (with per-service memory caps) and a journald size cap
* a 4 GiB swap file if the box has less than 3.5 GiB of swap (`--swap-gb=N` to change it, `0` to skip)

It also creates `config.yaml`, plus `.env` with mode 600. Re-running it is safe.

Activate the venv for the commands below:

```bash
source ~/clipper/.venv/bin/activate
```

## 3. Configure

### 3.1 `.env` (secrets only)

```bash
nano ~/clipper/.env
```

| Variable | Needed for | Where to get it |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | always | Telegram → @BotFather → `/newbot` |
| `TWITCH_CLIENT_ID`, `TWITCH_CLIENT_SECRET` | live_twitch campaigns | https://dev.twitch.tv/console/apps → Register (category: Application Integration, redirect `http://localhost`) |
| `META_APP_ID`, `META_APP_SECRET` | Instagram | Meta app → App settings → Basic (used for `debug_token`; see 4.3) |
| `ANTHROPIC_API_KEY` | only if you opt in to `anthropic_api` (see 4.5) | https://console.anthropic.com |

Secrets live only in `.env` and `tokens/`. Both are git-ignored, and the logs redact token values.

### 3.2 `config.yaml`

```bash
nano ~/clipper/config.yaml
```

The file is hot-reloaded. If an edit is invalid, the services log the error and keep running on the previous config. Check your edits with:

```bash
python -m clipper check-config
```

Campaign fields:

| Field | Meaning |
|---|---|
| `name`, `campaign_url`, `active` | identity. The URL is put in every submission message |
| `source_mode` | `file` or `live_twitch` |
| `source` | file: `{url: ...}` (yt-dlp or a direct link) or `{path: /dir/or/file}`. live: `{streamers: [a, b]}` (1–2) |
| `rate_per_1k` | `{youtube: $, instagram: $, tiktok: $}` per 1,000 views, used for estimated earnings |
| `min_payout`, `max_payout` | per-post estimate is $0 below min and capped at max |
| `allowed_platforms` | any of `youtube`, `instagram`, `tiktok` |
| `rules.min_s` / `rules.max_s` | clip length bounds |
| `rules.required_tags` | hashtags that must appear (the LLM output is validated, and so is the gate) |
| `rules.required_text` | text that must appear in the caption (e.g. `@brand`) |
| `rules.banned_words` | rejected anywhere (transcript, hook, caption, tags) |
| `rules.keep_original_audio` | `true`: audio is untouched (no loudnorm, no slow-mo) |
| `facecam_crop`, `content_crop` | fractions `{x, y, w, h}` of the source frame. With a facecam crop, live clips use the split layout (facecam top, gameplay bottom) |
| `layout` | `auto` / `split` / `center_crop` / `blur_fit` |
| `max_clips_per_day` | clips produced per campaign per day (owner time zone) |
| `max_variants` | file mode: total distinct variants per source (default 12) |
| `submit_window_sensitive` | post only while you are awake (Cairo 09:00–01:00), so you can submit quickly |
| `edit_styles` | subset of `standard, punch_in, wait_for_it, text_theory, slowmo_detail` |

Posting rules (top-level `posting`):

* **Windows:** 11:00–14:00 and 18:00–23:00 America/New_York.
* **Limits:** at most 6 posts per day per platform, at least 90 minutes apart.
* **Instagram:** also checked against its own 50-per-24h publishing limit.
* **TikTok:** handoffs are not time-windowed, because you post them yourself.

## 4. Credentials

### 4.1 Telegram (on the server)

```bash
python -m clipper.auth telegram
```

When the command prompts you, send any message to your bot from your own Telegram account. That saves
`tokens/telegram.json` with your chat id. The bot only answers that chat.

### 4.2 YouTube (browser OAuth on your laptop, then copy the token)

1. In https://console.cloud.google.com, create a project. Then **APIs & Services → Library**: enable
   **YouTube Data API v3** and **YouTube Analytics API**.
2. **OAuth consent screen**:
   * User type **External**. Add yourself as a test user while setting it up.
   * Then click **Publish app** so the status is **In production**. Apps in *Testing* get refresh tokens that expire after 7 days.
3. **Credentials → Create credentials → OAuth client ID → Desktop app**, then download the JSON as `client_secret.json`.
4. On your **laptop**, which has a browser:

   ```bash
   git clone https://github.com/marwansalah101/whop-ads-clipper.git && cd whop-ads-clipper
   ```

   ```bash
   python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-auth.txt
   ```

   ```bash
   python -m clipper.auth youtube --client-secrets /path/to/client_secret.json --tokens-dir tokens
   ```

   Sign in with the channel's Google account and approve the scopes (`youtube.upload`, `youtube.readonly`, `yt-analytics.readonly`).
5. Copy the token to the server:

   ```bash
   scp tokens/youtube.json ubuntu@<server-ip>:~/clipper/tokens/youtube.json
   ```

   ```bash
   ssh ubuntu@<server-ip> chmod 600 ~/clipper/tokens/youtube.json
   ```

> **Unaudited projects (default `platforms.youtube.audited: false`):** Google forces uploads from API projects
> that haven't passed the YouTube API Services audit to **private**. clipper uploads them private on purpose and
> sends you a Telegram **"Make public"** message with the YouTube Studio link and a **✅ Done** button:
> 1. Open the link, set *Visibility → Public*, save.
> 2. Tap **Done**. The post becomes `published` and the Whop submission message follows.
>
> If you make it public without tapping Done, the poster notices within 30 minutes (`videos.list`, 1 quota unit) and
> continues by itself. During quiet hours these messages are batched into the 09:00 digest. A video still private after
> 48 h is re-listed in **every** digest until it's done. Submit the audit form, then set `audited: true` to post
> directly with `privacy` (public/unlisted).
>
> **Quota:** 10,000 units/day by default. An upload costs about 100 units since Dec 2025 (it was about 1,600). The costs are in
> config (`upload_cost_units`, `list_cost_units`, `daily_quota_units`), and a guard defers uploads when the
> Pacific-time day's budget is spent.

### 4.3 Instagram (Meta "Unified login" token on graph.facebook.com)

clipper publishes Reels and reads insights through `graph.facebook.com/{version}/{ig_user_id}/...` with a
**system-user token** (recommended: it can be set to never expire) or a user token.

1. The Instagram account must be **Professional** (Business or Creator) and linked to a Facebook Page you manage.
2. At https://developers.facebook.com, **Create app** (type *Business*) and add the **Instagram** product.
3. **Redirect URL on a real HTTPS domain.** Under the app's login settings, add a valid OAuth redirect URI on a domain you
   control, for example `https://clips.example.com/auth/callback`. Meta rejects `localhost` and plain `http` URLs.
   The page doesn't need to do anything; it only has to be an HTTPS URL on your domain. Your named Cloudflare Tunnel
   hostname (§4.4) works.
4. **Instagram Tester.** In **App roles → Roles → Instagram Testers**, add your IG account. Then accept the invite in the
   Instagram app under *Settings → Website permissions → Apps and websites → Tester invites*. Skip this step if the app
   is Live.
5. **Generate access tokens.** Use either the app dashboard's **Generate access tokens** button, or
   **Business settings → Users → System users → Add**:
   * Give the system user the Page and the Instagram account as assets.
   * Click **Generate new token** and pick the app.
   * Choose **Never** for token expiration.
   * Tick these permissions: `instagram_basic`, `instagram_content_publish`, `instagram_manage_insights`,
     `pages_show_list`, `pages_read_engagement` and `business_management`.
6. Put the Meta **App ID / App secret** (App settings → Basic) into `.env` as `META_APP_ID` and `META_APP_SECRET`.
   clipper uses them for `debug_token`. `IG_APP_ID` / `IG_APP_SECRET` are accepted as a fallback.
7. Store the token:

   ```bash
   python -m clipper.auth instagram --token <TOKEN>
   ```

   If clipper can't find the account automatically, pass its id:

   ```bash
   python -m clipper.auth instagram --token <TOKEN> --ig-user-id <IG_USER_ID>
   ```

   The command:
   * checks the token with `debug_token` and accepts type `SYSTEM_USER` or `USER`
   * finds the IG account id through `me/accounts{instagram_business_account}`, then `me/instagram_accounts`, then the
     Business's `instagram_accounts`
   * saves the token, `ig_user_id` and `host=graph.facebook.com` to `tokens/instagram.json` (mode 600)
   * warns about any missing scopes
8. `python -m clipper check` prints the IG username, token type, expiry and any missing required scopes
   (`instagram_content_publish`, `instagram_manage_insights`), for example:

   ```
   OK   instagram  @clipsacct · token SYSTEM_USER · expires never · missing scopes: none
   ```

**Expiry:**

* `expires_at == 0` (a never-expiring system-user token): nothing is scheduled.
* Otherwise you get an alert **7 days before expiry**. When the token expires, the Instagram queue pauses and clips are kept.
* To replace a token, generate a new one, re-run `--token`, then send `/resume instagram`. Unified tokens are regenerated, not refreshed.

<details><summary>Legacy: Instagram API with Instagram Login (graph.instagram.com)</summary>

This route is used only if `tokens/instagram.json` has `host: graph.instagram.com`, or was written by an older version with
no `host` field. It needs `IG_APP_ID`, `IG_APP_SECRET` and `IG_REDIRECT_URI`. Store the token with one of:

```bash
python -m clipper.auth instagram --short-token <TOKEN>
```

```bash
python -m clipper.auth instagram
```

The poster refreshes this token every 30 days. You can also refresh it by hand:

```bash
python -m clipper.auth instagram --refresh
```

</details>

### 4.4 Cloudflare Tunnel (serves the mp4 to Instagram)

Instagram downloads each Reel from a `video_url`. The poster serves every file once, under a random 256-bit path, through a tunnel, and deletes the file after publish.

* **Quick tunnel (default, no account):** set `serve.public_base_url: null` and `serve.quick_tunnel: true`.
  The poster runs `cloudflared tunnel --url http://127.0.0.1:8787` itself and reads the `trycloudflare.com` URL from its output.
* **Named tunnel (recommended for 24/7):** needs a domain on Cloudflare. Run these in order:

  ```bash
  cloudflared tunnel login
  ```

  ```bash
  cloudflared tunnel create clipper
  ```

  ```bash
  cloudflared tunnel route dns clipper clips.example.com
  ```

  ```bash
  mkdir -p ~/.cloudflared && cat > ~/.cloudflared/config.yml <<'EOF'
  tunnel: clipper
  credentials-file: /home/ubuntu/.cloudflared/<TUNNEL-ID>.json
  ingress:
    - hostname: clips.example.com
      service: http://127.0.0.1:8787
    - service: http_status:404
  EOF
  ```

  ```bash
  sudo cloudflared --config /home/ubuntu/.cloudflared/config.yml service install
  ```

  ```bash
  sudo systemctl enable --now cloudflared
  ```

  Then set `serve.public_base_url: https://clips.example.com` in `config.yaml`.

### 4.5 LLM for selection

The default chain is `llm.chain: [codex_exec, heuristic]`. `codex exec` runs with your **ChatGPT** login.
`OPENAI_API_KEY` and `CODEX_API_KEY` are removed from codex's environment, so an API key is never used by mistake.
Do one of the following:

* **Option A (reliable):** on your laptop, log in:

  ```bash
  codex login
  ```

  Then copy the auth file to the server:

  ```bash
  ssh ubuntu@<server-ip> mkdir -p ~/.codex
  ```

  ```bash
  scp ~/.codex/auth.json ubuntu@<server-ip>:~/.codex/auth.json
  ```

* **Option B:** enable device-code login in ChatGPT → Settings → Security, then on the server:

  ```bash
  codex login --device-auth
  ```

Every 30 minutes the worker sends **one** call with all pending candidates. The output must be strict JSON that matches the schema.
It is validated with pydantic and retried once. If it still fails, that batch falls back to the heuristic selector and you get an alert.
`anthropic_api` (default model `claude-opus-5-5`) is opt-in only. It is used when all three of these are true:
* it is listed in `llm.chain`, e.g. `[codex_exec, anthropic_api, heuristic]`
* `llm.anthropic.enabled: true`
* `ANTHROPIC_API_KEY` is set

It is never part of the default chain. `chain: [heuristic]` disables LLMs entirely.

## 5. Verify

```bash
python -m clipper check
```

This validates Telegram, YouTube, Instagram, Twitch and the binaries. It also runs a **real `codex exec` smoke test**
(with `OPENAI_API_KEY` removed) and reports whether it used your ChatGPT login, for example:

```
OK   codex      codex exec OK, used ChatGPT login (Logged in using ChatGPT; OPENAI_API_KEY unset)
```

It exits non-zero on any failure, including when codex is logged in with an API key instead of ChatGPT.
If a platform is enabled but has no token, the poster exits with code 2 and systemd will not restart-loop it.
Either finish that platform's credentials or set `platforms.<name>.enabled: false`.

To measure speed and memory on this box:

```bash
python -m clipper bench
```

Each stage runs alone in a fresh process. The bench prints its time and **peak RSS**: the Python process plus the
largest child it starts, such as ffmpeg or the whisper job. It warns, and exits 1, if any stage goes over 1.4 GB, the
worker's `MemoryMax`. It waits for the heavy-job lock, so it's safe to run while the worker is up. Example output (illustrative: the scenes/render memory figures were measured in development, while the whisper figures and timings are t4g.small estimates):

```
stage        time    python     child   peak RSS
idle         0.1s      50MB       0MB       50MB   idle
scenes       5.5s     146MB      72MB      217MB   scenes (60s 1080p)
whisper      9.0s      43MB     480MB      523MB   whisper (60s)
render      75.0s      43MB     415MB      458MB   render (45s)
OK: worst stage 523 MB <= 1400 MB limit (stages never run concurrently)
```

If the capture or poster service gets OOM-killed (`journalctl -k | grep -i oom`), raise that unit's `MemoryMax` (for
example, capture to 400M when watching 2 streamers). With a quick tunnel, cloudflared runs inside the poster's
200M budget; a named tunnel runs as its own service.

## 6. Run

```bash
sudo systemctl enable --now clipper.target
```

```bash
systemctl --no-pager status 'clipper-*'
```

To follow the logs (journald, plus rotated files in `data/logs/`):

```bash
journalctl -u 'clipper-*' -f
```

Restart everything:

```bash
sudo systemctl restart clipper.target
```

Restart one service:

```bash
sudo systemctl restart clipper-worker
```

### Updating

```bash
cd ~/clipper && git pull && ./install.sh && sudo systemctl restart clipper.target
```

## 7. Daily use (Telegram)

* **After every publish:** a message with the campaign URL, the post URL and a **✅ Submitted** button. Submit the post on Whop, then tap the button.
* **YouTube while unaudited:** first a 🔒 **Make public** message (Studio link + **✅ Done**). The submission message comes after you tap Done.
* **TikTok:** the mp4 plus the caption and hashtags. Post it manually, submit it, then tap ✅.
* **Quiet hours (01:00–09:00 Cairo):** nothing is sent. At **09:00** you get one digest (unsubmitted posts with buttons, TikToks
  to post, overnight alerts) and the **daily summary**: per-campaign clips made, posted, submitted, views and estimated earnings,
  plus the weekly audience country split (US share).
* **Commands:**
  * `/status`: queues, paused platforms, service heartbeats
  * `/pending`: posts waiting for submission, plus YouTube uploads still private
  * `/summary`
  * `/pause <platform>` and `/resume <platform>`
* **Alerts:**
  * token or refresh failures (the platform is paused; clips are kept)
  * capture down for more than 10 min while a streamer is live
  * disk over 85 %
  * queue stuck for more than 6 h
  * LLM failures, source or render failures
  * a live buffer that hits its size cap
* **Disk hygiene:** rendered files are deleted 7 days after all their posts are done. Database rows are kept. Original sources are kept.

## 8. How clips are made

**File mode**

1. The source is downloaded once, and the original is kept.
2. PySceneDetect cuts, audio RMS peaks and the whisper transcript are combined into an interest score.
3. Peaks become windows snapped to sentence and scene boundaries.
4. Variants differ by at least 5 s of start time **or** by edit style (punch-in, slow-mo detail, "wait for it", text-overlay theory).
5. Generation stops at `max_variants`.

**Live mode**

1. Helix is polled every 60 s and starts or stops capture.
2. `streamlink | ffmpeg` writes 10 s segments into a rolling 15 min buffer with a hard size cap.
3. Chat is read over anonymous IRC. A spike is a 5 s message rate with z > 3 against a 10 min baseline (and at least 2.5× the baseline mean).
4. A spike gets a boost if audio RMS is more than 2× the rolling median within ±10 s.
5. Spikes within 45 s merge, with a cap of 6 per hour per streamer.
6. The window from −40 s to +20 s is copied out right away.
7. Windows that ad breaks or reconnects cut below 80 % are dropped.

**Render** (ffmpeg, 1080×1920, `-threads 2`, one at a time)

* Layout is split (facecam top, gameplay bottom), center crop, or a blurred-background fit.
* The hook is shown for the first 3 s. Word-by-word captions with highlighting are burned in from the whisper word timestamps.
* Audio goes through loudnorm to −14 LUFS unless `keep_original_audio` is set.
* The bitrate is capped so files fit Telegram's 50 MB.

**Gate**

* Rejects clips that are outside min/max length, more than 50 % silent, under 10 words (live), or that use banned words.
* Dedupe against all your own clips:
  * transcript similarity > 0.8, or
  * an overlapping source range with the same edit style. That means a start less than 5 s apart, or more than 75 % overlap.

## 9. Development

Tests run fully offline. They use synthetic ffmpeg media, fake chat logs, a fake IRC server and mocked APIs.

```bash
pip install -r requirements-dev.txt
```

```bash
pytest
```

| Path | What |
|---|---|
| `clipper/config.py` | pydantic config + hot reload |
| `clipper/db.py` | SQLite WAL schema/helpers |
| `clipper/capture/` | file downloads; Twitch Helix, IRC chat, segment buffer, live service |
| `clipper/detect/` | scenes, audio, file variants, chat spikes |
| `clipper/transcribe.py` | faster-whisper wrapper |
| `clipper/select/` | prompt/schema/validation, codex_exec, anthropic_api, heuristic, batch runner |
| `clipper/render.py` | ffmpeg filtergraph + ASS captions |
| `clipper/gate.py` | quality gate + dedupe |
| `clipper/post/` | YouTube, Instagram, file server/tunnel, posting rules |
| `clipper/poster.py`, `clipper/bot.py`, `clipper/worker.py` | services |
| `clipper/track.py`, `clipper/ops.py` | metrics/earnings/summary, ops checks + hygiene |
| `clipper/auth/` | `python -m clipper.auth youtube|instagram|telegram|check` |

Out of scope by design: Kick, multiple accounts, a web UI, and any automation of Whop or Content Rewards.
