#!/usr/bin/env bash
# The full run starts again from the release, only after a matched simulator check.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then
    source .runtime/fast-env.sh
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
case "${1:-all}" in
  pilot|all)
    python -m nomoswam.semantic.rt_pairs --all-tasks
    python -m nomoswam.semantic.rt_pairs --all-tasks --checkpoint fastwam-robotwin-384-release --replan 24
    python -m nomoswam.semantic.rt_wam_train --pilot
    candidate=$(python - <<'PY'
from nomoswam.config import read
from nomoswam.semantic.rt_wam_train import location, settings
print(read(location(settings(True))/"selection.json")["id"])
PY
)
    python -m nomoswam.semantic.rt_pairs --all-tasks --checkpoint "$candidate" --replan 24
    if [[ ${1:-all} == pilot ]]; then exit 0; fi
    ;;
  full) ;;
  *) echo "usage: $0 [pilot|full|all]" >&2; exit 2 ;;
esac
exec python -m nomoswam.semantic.rt_wam_train --full
