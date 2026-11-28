#!/usr/bin/env bash
# Downloads GPT-2 weights from Hugging Face. The files are never committed (see .gitignore).
#   tools/download-weights.sh          → GPT-2 small  (124M, ~550 MB) into ./weights
#   tools/download-weights.sh medium   → GPT-2 medium (355M, ~1.5 GB) into ./weights/gpt2-medium
set -euo pipefail

SIZE="${1:-small}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)/weights"
case "$SIZE" in
  small)  REPO="gpt2";        DIR="$ROOT" ;;
  medium) REPO="gpt2-medium"; DIR="$ROOT/gpt2-medium" ;;
  *) echo "Unknown size '$SIZE'. Use: small, medium" >&2; exit 1 ;;
esac

BASE="https://huggingface.co/openai-community/$REPO/resolve/main"
mkdir -p "$DIR"

for f in model.safetensors vocab.json merges.txt; do
  if [ -f "$DIR/$f" ]; then
    echo "✓ $f (already there)"
  else
    echo "↓ $f"
    curl -fL --progress-bar -o "$DIR/$f.part" "$BASE/$f"
    mv "$DIR/$f.part" "$DIR/$f"
  fi
done

echo "Weights ready in $DIR"
