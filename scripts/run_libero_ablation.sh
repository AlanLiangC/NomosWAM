#!/usr/bin/env bash
# Each arm is a fresh, end-to-end run. Completed arms verify their ledger and exit.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then
    source .runtime/fast-env.sh
fi
logs=.runtime/logs/libero-ablation
mkdir -p "$logs"
for seed in 42 73 137; do
    for arm in full no_align zero_margin; do
        echo "$(date -u +%FT%TZ) $arm $seed" | tee -a "$logs/jobs.log"
        bash scripts/train_semantic.sh --ablation "$arm" --train-seed "$seed" \
            >> "$logs/$arm-$seed.log" 2>&1
    done
done
