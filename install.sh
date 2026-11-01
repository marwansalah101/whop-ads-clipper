#!/usr/bin/env bash
# clipper installer for Ubuntu 24.04 LTS (target: AWS EC2 t4g.small, ARM64, 2 GiB RAM; amd64 also works).
# Uses the system Python 3.12 and ffmpeg 6.1 from the Ubuntu archive (no PPAs).
# Idempotent: safe to re-run after `git pull`.
#
#   ./install.sh                 # system deps, venv, codex, cloudflared, whisper model, systemd units
#   ./install.sh --no-codex      # skip the codex CLI
#   ./install.sh --swap-gb=4     # swap file size (created only if total swap < 3.5 GiB; 0 = skip)
#   ./install.sh --enable        # also enable + start clipper.target (after config/tokens are ready)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
WITH_CODEX=1
ENABLE=0
SWAP_GB=4
for arg in "$@"; do
  case "$arg" in
    --no-codex) WITH_CODEX=0 ;;
    --enable) ENABLE=1 ;;
    --swap-gb=*) SWAP_GB="${arg#--swap-gb=}" ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33mWARN: %s\033[0m\n' "$*" >&2; }
SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

ARCH="$(dpkg --print-architecture)"   # arm64 | amd64
case "$ARCH" in
  arm64) CF_ARCH=arm64; CODEX_TRIPLE=aarch64-unknown-linux-musl ;;
  amd64) CF_ARCH=amd64; CODEX_TRIPLE=x86_64-unknown-linux-musl ;;
  *) echo "unsupported architecture $ARCH" >&2; exit 1 ;;
esac
. /etc/os-release
[ "${VERSION_ID:-}" = "24.04" ] || warn "tested on Ubuntu 24.04, this is ${PRETTY_NAME:-unknown}"

log "Memory: swap + swappiness (2 GiB hosts need a swap safety margin)"
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
SWAP_MB=$(awk '/SwapTotal/ {print int($2/1024)}' /proc/meminfo)
echo "RAM ${MEM_MB} MB, swap ${SWAP_MB} MB"
if [ "$SWAP_GB" -gt 0 ] && [ "$SWAP_MB" -lt 3584 ] && [ ! -f /swapfile ]; then
  $SUDO fallocate -l "${SWAP_GB}G" /swapfile || $SUDO dd if=/dev/zero of=/swapfile bs=1M count=$((SWAP_GB * 1024))
  $SUDO chmod 600 /swapfile
  $SUDO mkswap /swapfile
  $SUDO swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | $SUDO tee -a /etc/fstab >/dev/null
  echo "created ${SWAP_GB} GiB /swapfile"
fi
printf 'vm.swappiness=10\nvm.vfs_cache_pressure=100\n' | $SUDO tee /etc/sysctl.d/99-clipper.conf >/dev/null
$SUDO sysctl -q --system || true
[ "$MEM_MB" -lt 1800 ] && warn "less than 2 GiB RAM: renders and whisper will swap heavily"

log "System packages"
$SUDO apt-get update -y
$SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y ca-certificates curl git \
  ffmpeg fonts-dejavu-core build-essential pkg-config sqlite3 \
  python3 python3-venv python3-dev \
  fonts-inter fonts-noto-color-emoji libraqm0 libfribidi0 libharfbuzz0b \
  tesseract-ocr wamerican
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
  || { echo "need Python >= 3.12 (Ubuntu 24.04 ships 3.12); found $(python3 -V)" >&2; exit 1; }
echo "python: $(python3 -V)   ffmpeg: $(ffmpeg -version | head -n1 | cut -d' ' -f3)"
ffmpeg -hide_banner -filters 2>/dev/null | grep -q " ass " || warn "ffmpeg lacks the 'ass' filter (libass); captions will fail"

log "cloudflared ($CF_ARCH)"
if ! command -v cloudflared >/dev/null 2>&1; then
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/cloudflared.deb" \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${CF_ARCH}.deb"
  $SUDO dpkg -i "$tmp/cloudflared.deb"
  rm -rf "$tmp"
fi
cloudflared --version || true

if [ "$WITH_CODEX" -eq 1 ]; then
  log "codex CLI ($CODEX_TRIPLE)"
  if ! command -v codex >/dev/null 2>&1; then
    tmp="$(mktemp -d)"
    if curl -fsSL -o "$tmp/codex.tgz" \
        "https://github.com/openai/codex/releases/latest/download/codex-${CODEX_TRIPLE}.tar.gz"; then
      tar -xzf "$tmp/codex.tgz" -C "$tmp"
      bin="$(find "$tmp" -maxdepth 2 -type f -name 'codex*' ! -name '*.tgz' | head -n1)"
      $SUDO install -m 0755 "$bin" /usr/local/bin/codex
    else
      warn "could not download codex; install it later (npm i -g @openai/codex) or use llm.provider: heuristic/anthropic_api"
    fi
    rm -rf "$tmp"
  fi
  command -v codex >/dev/null 2>&1 && codex --version || true
fi

log "Python virtualenv"
cd "$DIR"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --upgrade pip wheel
.venv/bin/pip install -r requirements.txt

log "Expose venv tools on the system PATH (cron, interactive shells)"
for t in streamlink yt-dlp; do
  [ -x "$DIR/.venv/bin/$t" ] && $SUDO ln -sf "$DIR/.venv/bin/$t" "/usr/local/bin/$t"
done

log "Directories, config and secrets files"
mkdir -p data tokens
chmod 700 data tokens
[ -f config.yaml ] || { cp config.example.yaml config.yaml; echo "created config.yaml (edit it)"; }
if [ ! -f .env ]; then cp .env.example .env; echo "created .env (fill in secrets)"; fi
chmod 600 .env
[ -n "${SUDO_USER:-}" ] && chown -R "$RUN_USER:$RUN_USER" "$DIR/data" "$DIR/tokens" "$DIR/.env" "$DIR/config.yaml" "$DIR/.venv"

log "Pre-downloading the whisper model (base.en, int8)"
sudo -u "$RUN_USER" "$DIR/.venv/bin/python" - <<'PY' || warn "model download failed; it will be fetched on first use"
from faster_whisper import WhisperModel
WhisperModel("base.en", device="cpu", compute_type="int8", download_root="data/models")
print("whisper model ready")
PY

log "Headline fonts (TikTok Sans, OFL; Inter SemiBold is the fallback) and the face model"
FONT_DIR=/usr/local/share/fonts/tiktok-sans
if [ ! -s "$FONT_DIR/TikTokSans.ttf" ]; then
  $SUDO mkdir -p "$FONT_DIR"
  $SUDO curl -fsSL -o "$FONT_DIR/TikTokSans.ttf" \
    "https://raw.githubusercontent.com/google/fonts/main/ofl/tiktoksans/TikTokSans%5Bopsz,slnt,wdth,wght%5D.ttf" \
    && $SUDO fc-cache -f >/dev/null 2>&1 || warn "TikTok Sans download failed; headlines use Inter SemiBold"
fi
mkdir -p data/models
YUNET=data/models/face_detection_yunet_2023mar.onnx
YUNET_SHA=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
if ! echo "$YUNET_SHA  $YUNET" | sha256sum -c --status 2>/dev/null; then
  # media.githubusercontent.com serves the Git LFS object (raw.githubusercontent.com only has the pointer)
  curl -fsSL -o "$YUNET" \
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    && echo "$YUNET_SHA  $YUNET" | sha256sum -c --status \
    || { rm -f "$YUNET"; warn "YuNet face model download failed; reaction zooms centre on the frame instead of a face"; }
fi
[ -n "${SUDO_USER:-}" ] && chown -R "$RUN_USER:$RUN_USER" "$DIR/data/models"
sudo -u "$RUN_USER" "$DIR/.venv/bin/python" -c "from PIL import features; import sys; \
sys.exit(0 if features.check('raqm') else 1)" || warn "Pillow has no raqm layout: emoji/ZWJ headlines may render wrong"

log "systemd units"
for f in systemd/clipper-*.service systemd/clipper.target; do
  sed -e "s|@USER@|$RUN_USER|g" -e "s|@DIR@|$DIR|g" -e "s|@HOME@|$RUN_HOME|g" "$f" \
    | $SUDO tee "/etc/systemd/system/$(basename "$f")" >/dev/null
done
$SUDO mkdir -p /etc/systemd/journald.conf.d
$SUDO cp systemd/journald-clipper.conf /etc/systemd/journald.conf.d/clipper.conf
$SUDO systemctl restart systemd-journald || true
$SUDO systemctl daemon-reload

if [ "$ENABLE" -eq 1 ]; then
  log "Enabling and starting clipper.target"
  $SUDO systemctl enable --now clipper.target
  $SUDO systemctl --no-pager status 'clipper-*' || true
fi

cat <<EOF

Installed. Next steps (see README.md):
  1. edit $DIR/config.yaml and $DIR/.env
  2. credentials:  .venv/bin/python -m clipper.auth telegram   (+ youtube on your laptop, instagram, codex login)
  3. verify:       .venv/bin/python -m clipper check            (runs a real codex exec smoke test)
  4. memory check: .venv/bin/python -m clipper bench            (peak RSS per stage, warns > 1.4 GB)
  5. start:        sudo systemctl enable --now clipper.target
  6. logs:         journalctl -u 'clipper-*' -f      (also $DIR/data/logs/)
EOF
