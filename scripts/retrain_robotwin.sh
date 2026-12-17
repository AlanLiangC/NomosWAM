#!/usr/bin/env bash
# The full launcher rechecks every rollout and the exact final pilot checkpoint.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then
    source .runtime/fast-env.sh
fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
python -m nomoswam.semantic.rt_pairs
bash scripts/train_semantic.sh --experiment robotwin_pilot
candidate=$(python - <<'PY'
from nomoswam.config import RUNS, config, read
cfg = config("experiment/robotwin_recovery")
print(read(RUNS / "experiments" / (cfg["name"] + "-pilot") / "progress.json")["id"])
PY
)
python -m nomoswam.semantic.rt_pairs --checkpoint "$candidate" --replan 10 --blend
python -m nomoswam.semantic.rt_pairs --replan 10 --blend
exec bash scripts/train_semantic.sh --experiment robotwin_recovery
