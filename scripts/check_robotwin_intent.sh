#!/usr/bin/env bash
# Start the RoboTwin pair once the first matched LIBERO dev results are on disk.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then source .runtime/fast-env.sh; fi
logs=.runtime/logs/e1
mkdir -p "$logs"
exec 8>"$logs/robotwin.lock"
flock -n 8 || exit 1
until [[ -s runs/experiments/libero_100pct-E1-seed42-intent/efficiency.json &&
         -s runs/experiments/libero_100pct-B2-seed42-intent/efficiency.json ]]; do
    if flock -n "$logs/screen.lock" true; then
        echo 'LIBERO screen stopped before matched dev results' >&2
        exit 1
    fi
    sleep 30
done
for arm in E1 B2; do
    echo "$(date -u +%FT%TZ) RoboTwin $arm to 100"
    bash scripts/train_intent.sh robotwin "$arm" 100 >>"$logs/robotwin-${arm,,}.log" 2>&1
done
# Use the existing queue. Record the job before waiting so a resumed check does not duplicate it.
python -u - <<'PY'
from nomoswam.config import RUNS, atomic, read
from nomoswam.orchestration import dispatch, store
path = RUNS/"experiments/robotwin_100pct-E1-seed42-intent/early-pair.json"
if path.exists():
    jid = read(path)["id"]
    if store.job(jid)["state"] in ("cancelled", "failed"):
        raise RuntimeError(f"Inspect the existing job {jid} before retrying")
else:
    names = [f"robotwin_100pct-{arm}-seed42-intent-s1-0000100" for arm in ("B2","E1")]
    job = store.submit(names, suites=["demo_clean","demo_randomized"],
                       selected=["adjust_bottle","lift_pot"], seed=777, trials=1, instruction="unseen")
    jid = job["id"]
    atomic(path, {"id":jid,"scope":"early wiring check only"})
print("RoboTwin paired check", jid, flush=True)
print(dispatch.wait(jid)["models"], flush=True)
PY
