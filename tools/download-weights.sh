#!/usr/bin/env bash
# Downloads GPT-2 small (124M) from Hugging Face into ./weights.
# The files are ~550 MB and are never committed (see .gitignore).
set -euo pipefail

BASE="https://huggingface.co/openai-community/gpt2/resolve/main"
DIR="$(cd "$(dirname "$0")/.." && pwd)/weights"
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
