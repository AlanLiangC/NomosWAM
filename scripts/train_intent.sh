#!/usr/bin/env bash
# Launch from the checkout. Resume through the same CLI and persistent GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then source .runtime/fast-env.sh; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
unset NOMOS_RESUME_CACHE
bench="${1:?libero or robotwin}"
variant="${2:?B2 or E1}"
limit="${3:?global pause step}"
case "$bench:$variant" in libero:B2|libero:E1|robotwin:B2|robotwin:E1) ;; *) exit 2 ;; esac
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2
exec nomos train --experiment "${bench}_100pct" --variant "$variant" --schedule intent \
  --seed 42 --gpus 8 --micro "${NOMOS_MICRO:-8}" --batch 64 --workers 2 --cache --until-step "$limit"
