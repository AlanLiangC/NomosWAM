#!/usr/bin/env bash
# Keep the local console available after disconnect. Evaluations share runs/queue.db.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
source .venv/bin/activate
if [[ -f .runtime/fast-env.sh ]]; then
    source .runtime/fast-env.sh
fi
socket="$TMPDIR/nomos-portal.sock"
log=".runtime/logs/portal/8772.log"
url=http://127.0.0.1:8772
mkdir -p "$(dirname "$log")"

if [[ ${1:-} == --foreground ]]; then
    exec nomos serve --port 8772 >> "$log" 2>&1
fi

portal_ready() {
    curl --noproxy '*' --max-time 4 -fs "$url/api/state" |
        python -c 'import json,sys; data=json.load(sys.stdin); sys.exit(not {"jobs","runs","models"} <= data.keys())' 2>/dev/null
}

if [[ ! -f web/dist/index.html ]]; then
    npm --prefix web run build
fi
if ! portal_ready && ! tmux -S "$socket" has-session -t '=nomos-web' 2>/dev/null; then
    tmux -S "$socket" new-session -d -s nomos-web -c "$PWD" \
        'exec bash scripts/serve_portal.sh --foreground'
fi
for ((attempt=0; attempt<30; attempt++)); do
    if portal_ready && curl --noproxy '*' --max-time 4 -fs "$url/" | grep -q 'id="root"'; then
        echo "$url/"
        exit 0
    fi
    sleep 1
done
echo "NomosWAM console did not become ready. See $log" >&2
exit 1
