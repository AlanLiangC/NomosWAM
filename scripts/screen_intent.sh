#!/usr/bin/env bash
# Paired first two epochs. Each pause boundary also completes its due dev job.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
logs=.runtime/logs/e1
mkdir -p "$logs"
exec 9>"$logs/screen.lock"
flock -n 9 || exit 1
export NOMOS_KEEP_VIDEO_BLOCKS="${NOMOS_KEEP_VIDEO_BLOCKS:-20}"
run_arm() {
    local arm="$1" step="$2" output="$logs/${1,,}.log"
    printf '%s  %s to %s\n' "$(date -u +%FT%TZ)" "$arm" "$step"
    if ! bash scripts/train_intent.sh libero "$arm" "$step" >>"$output" 2>&1; then
        echo "Stopped at $arm $step, see $output" >&2
        exit 1
    fi
}
run_arm E1 100
run_arm B2 100
for end in 851 1701 2551 3401 4252 5102 5952 6802; do
    run_arm E1 "$end"
    run_arm B2 "$end"
done
echo "Paired LIBERO screen complete $(date -u +%FT%TZ)"
