#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
unset NOMOS_RESUME_CACHE
exec python -u -m nomoswam.semantic.launch "$@"
