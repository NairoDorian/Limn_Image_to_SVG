#!/usr/bin/env bash
# Publish the model files Limn downloads to Hugging Face (NairoDorian/Unlimited-SVG-GGUF) and print
# the uploaded commit to pin in catalog/unlimited-svg-gguf.toml. Checks every file's sha256 against
# the catalog first: what is uploaded is what the app verifies. Needs a write login in the runtime
# folder's HF_HOME (`hf auth login`, run by the maintainer). Python and hf only through uv.
#   scripts/publish-models.sh <folder holding the .gguf files>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:?usage: publish-models.sh <folder holding the .gguf files>}"
REPO="NairoDorian/Unlimited-SVG-GGUF"
uvrun() { "$ROOT/scripts/uv-dev.sh" --project "$ROOT/worker" run --frozen --no-sync "$@"; }

uvrun hf auth whoami >/dev/null || { echo "not logged in: run hf auth login (HF_HOME in runtime/cache/hf)" >&2; exit 1; }

files=()
while IFS='|' read -r name sha; do
  got="$(sha256sum "$SRC/$name" | cut -d' ' -f1)"
  [ "$got" = "$sha" ] || { echo "sha256 mismatch: $name" >&2; exit 1; }
  echo "ok  $name"
  files+=("$name")
done < <(awk -F'"' '/^name = /{n=$2} /^sha256 = /{print n"|"$2}' "$ROOT/catalog/unlimited-svg-gguf.toml")

stage="$ROOT/runtime/cache/hf-upload"
rm -rf "$stage" && mkdir -p "$stage"
cp "$ROOT/release/huggingface/README.md" "$stage/README.md"
for f in "${files[@]}"; do ln "$SRC/$f" "$stage/$f" 2>/dev/null || cp "$SRC/$f" "$stage/$f"; done

uvrun hf repo create "$REPO" --repo-type model --exist-ok
uvrun hf upload "$REPO" "$stage" . --repo-type model --commit-message "Unlimited-SVG for llama.cpp: Q8_0, Q4_K_M, BF16 projector"
rm -rf "$stage"
uvrun python -I -c "from huggingface_hub import HfApi; print('revision', HfApi().model_info('$REPO').sha)"
