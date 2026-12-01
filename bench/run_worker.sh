#!/usr/bin/env bash
# The worker's trace on images, with the device's memory sampled every 250 ms (as reference/run.sh).
#   bench/run_worker.sh <out dir> <images...> [-- worker options, e.g. --precision int8-experts]
# Writes <out dir>/<image>/{output.txt,output.svg,tokens.json,metrics.json}, <out dir>/vram.csv, worker.log.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && (pwd -W 2>/dev/null || pwd))"
OUT="$1"; shift
IMAGES=(); OPTIONS=()
while (($#)); do
    if [[ "$1" == "--" ]]; then shift; OPTIONS=("$@"); break; fi
    IMAGES+=("$1"); shift
done
mkdir -p "$OUT"
export LIMN_MODEL_DIR="${LIMN_MODEL_DIR:-$ROOT/models/Unlimited-SVG}"

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
    -lms 250 > "$OUT/vram.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

"$ROOT/scripts/uv-dev.sh" --project "$ROOT/worker" run --frozen --no-sync \
    python -I -m limn_worker trace "${IMAGES[@]}" --out "$OUT" "${OPTIONS[@]}" 2> "$OUT/worker.log"
status=$?
kill $SMI 2>/dev/null
peak=$(cut -d, -f2 "$OUT/vram.csv" | sort -n | tail -1)
echo "exit=$status device_peak_mib=${peak:-?}" | tee -a "$OUT/worker.log"
grep '^\[worker\] {' "$OUT/worker.log" | cut -c10-
if ((status)); then grep -v '^\[worker\]' "$OUT/worker.log" | grep -iv 'pathfinder\|_load_dll' | tail -15; fi
exit $status
