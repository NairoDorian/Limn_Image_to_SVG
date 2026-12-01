#!/usr/bin/env bash
# Phase 0A: Baidu's reference script on one image, with the device's memory sampled every 250 ms.
#   bench/reference/run.sh <image> <out dir>
# Writes <out dir>/output.txt, output.svg, ref.log (stderr), vram.csv (nvidia-smi, whole device).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && (pwd -W 2>/dev/null || pwd))"
IMAGE="$(cd "$(dirname "$1")" && (pwd -W 2>/dev/null || pwd))/$(basename "$1")"
OUT="$2"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && (pwd -W 2>/dev/null || pwd))"
export LIMN_MODEL_DIR="${LIMN_MODEL_DIR:-$ROOT/models/Unlimited-SVG}"

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
    -lms 250 > "$OUT/vram.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

cd "$OUT"
start=$(date +%s)
"$ROOT/scripts/uv-dev.sh" --project "$ROOT/worker" run --frozen --no-sync \
    python -I "$ROOT/bench/reference/infer_hf_ref.py" "$IMAGE" 2> "$OUT/ref.log"
status=$?
end=$(date +%s)
kill $SMI 2>/dev/null
peak=$(cut -d, -f2 "$OUT/vram.csv" | sort -n | tail -1)
echo "exit=$status wall_s=$((end - start)) device_peak_mib=${peak:-?}" | tee -a "$OUT/ref.log"
grep '^\[ref\]' "$OUT/ref.log"
exit $status
