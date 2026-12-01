#!/usr/bin/env bash
# Development: uv with every Python location inside the repository's git-ignored runtime/ folder
# (MASTER_PLAN section 4). The app will set the same variables for the user's runtime folder.
#   scripts/uv-dev.sh --project worker sync
#   scripts/uv-dev.sh --project worker run python -I -m limn_worker ...
#   scripts/uv-dev.sh run --no-project --python 3.12 python -I bench/<script>.py ...
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && (pwd -W 2>/dev/null || pwd))"
RT="${LIMN_RUNTIME_DIR:-$ROOT/runtime}"
export UV_PYTHON_INSTALL_DIR="$RT/python"
export UV_PROJECT_ENVIRONMENT="${LIMN_ENV_DIR:-$RT/envs/transformers-dev}"
export UV_CACHE_DIR="$RT/cache/uv"
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_CONFIG=1
export HF_HOME="$RT/cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$RT/cache/torch"
export TRITON_CACHE_DIR="$RT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RT/cache/inductor"
export XDG_CACHE_HOME="$RT/cache/xdg"
export PYTHONUTF8=1
export PYTHONNOUSERSITE=1
exec uv "$@"
