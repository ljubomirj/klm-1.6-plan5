#!/usr/bin/env bash
# One-shot installer for klm-1.6-plan5-v11 (108 MB Q8_0) + klm-vm server on Android Termux / Linux.
set -euo pipefail

REPO_BASE="${KLM_HF_BASE:-https://huggingface.co/ljupco/klm-1.6-plan5-v11/resolve/main}"
INSTALL_DIR="${KLM_INSTALL_DIR:-$HOME/klm-mobile}"

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) BIN_REL="bin/klm-vm-android-arm64-bionic" ;;
  x86_64|amd64)  BIN_REL="bin/klm-vm-linux-x86_64" ;;
  *)
    echo "Unsupported prebuilt arch: $ARCH"
    echo "Build from source: download klm-vm-src/ (see README.md for Android NDK Bionic PIE recipe)."
    exit 1
    ;;
esac

mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

echo "==> Installing klm-1.6-plan5-v11 into $INSTALL_DIR ($ARCH -> $BIN_REL)"
curl -fL --retry 3 -o klm-vm                "$REPO_BASE/$BIN_REL"
curl -fL --retry 3 -o tokenizer.json        "$REPO_BASE/tokenizer.json"
curl -fL --retry 3 -o klm-cli-v11-q8.klmq   "$REPO_BASE/klm-cli-v11-q8.klmq"
curl -fL --retry 3 -o pi-models-snippet.json "$REPO_BASE/pi-models-snippet.json"
chmod +x klm-vm

echo ""
echo "==> Done! Start the local OpenAI-compatible server with:"
echo "  $INSTALL_DIR/klm-vm serve \\"
echo "    --model $INSTALL_DIR/klm-cli-v11-q8.klmq \\"
echo "    --tokenizer $INSTALL_DIR/tokenizer.json \\"
echo "    --model-name klm-cli-v11 \\"
echo "    --host 127.0.0.1 --port 8089 --threads 2 --max-ctx 4096"
echo "  (Note: --threads 2..4 is the sweet spot on Android phones; 6..8 threads collapses due to contention.)"
echo ""
echo "==> Optional hybrid cloud fallback (add flags):"
echo "    --big-url https://api.openai.com/v1 --big-api-key \"\$OPENAI_API_KEY\" --big-model gpt-4o-mini"
echo ""
echo "==> See $INSTALL_DIR/pi-models-snippet.json for ~/.pi/agent/models.json."
