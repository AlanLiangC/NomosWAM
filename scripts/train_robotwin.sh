#!/usr/bin/env bash
# Same end-to-end Semantic Alignment model. The pilot selects only its control adapter.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then
    source .runtime/fast-env.sh
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
runs="${NOMOS_RUNS:-$PWD/runs}"
if [[ ! -f "$runs/data/robotwin_100pct.json" ]]; then
    nomos prepare --benchmark robotwin --data-only
fi
if [[ ! -f "$runs/reports/robotwin-effect-screen/selection.json" ]]; then
    python -m nomoswam.semantic.rt_frames --screen-only
    python -m nomoswam.semantic.rt_text &
    lang=$!
    python -m nomoswam.semantic.rt_frames &
    frames=$!
    wait "$lang"
    python scripts/screen_robotwin.py
    python scripts/screen_robotwin.py --stage eval
    wait "$frames"
fi
exec bash scripts/train_semantic.sh --experiment robotwin_effect
