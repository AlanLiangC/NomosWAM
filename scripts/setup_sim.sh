#!/usr/bin/env bash
# Keep robosuite, SAPIEN and their CUDA requirements out of the training process.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/storage_env.sh
base="${NOMOS_RUNTIME:-$PWD/.runtime}"
target="${1:-all}"
case "$target" in all|libero|robotwin) ;; *) echo 'Usage: scripts/setup_sim.sh [all|libero|robotwin]' >&2; exit 2;; esac
mkdir -p "$base/sim" "$base/envs"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" UV_LINK_MODE=copy
prepare_env() {
    if [[ ! -x "$1/bin/python" ]]; then uv venv --python 3.11 "$1"; fi
    uv pip install --python "$1/bin/python" 'torch==2.7.1' 'torchvision==0.22.1' -r "$2"
}
if [[ "$target" != robotwin ]]; then
    envdir="$base/envs/lib311"
    prepare_env "$envdir" scripts/libero.requirements.txt
    uv pip install --python "$envdir/bin/python" --no-deps hf-libero==0.1.6
    path="$envdir/lib/python3.11/site-packages"
    # robosuite 1.4 hardcodes /tmp/robosuite.log even when TMPDIR is set.
    if [[ ! -e "$path/robosuite/macros_private.py" ]]; then
        cp scripts/robosuite_macros_private.py "$path/robosuite/macros_private.py"
    fi
    python scripts/libero_assets.py "$path/libero/libero/assets"
    if [[ ! -e "$base/sim/LIBERO" ]]; then ln -s "$path" "$base/sim/LIBERO"; fi
fi
if [[ "$target" != libero ]]; then
    envdir="$base/envs/rt311"
    prepare_env "$envdir" scripts/robotwin.requirements.txt
    root="$base/sim/RoboTwin"
    if [[ ! -d "$root" ]]; then cp -R third_party/FastWAM/third_party/RoboTwin "$root"; fi
    if [[ ! -f "$root/task_config/_eval_step_limit.yml" ]]; then
        curl -fsSL --retry 4 https://codeload.github.com/RoboTwin-Platform/RoboTwin/tar.gz/bf44be51cf5717a5595ce59447f2cf5263d2aa95 |
            tar -xz -C "$root" --wildcards --strip-components=1 '*/task_config/*'
    fi
    if [[ ! -d "$base/sim/curobo" ]]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v0.7.7 https://github.com/NVlabs/curobo.git "$base/sim/curobo"
    fi
    export MAX_JOBS="${MAX_JOBS:-6}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
    uv pip install --python "$envdir/bin/python" --no-build-isolation --no-deps -e "$base/sim/curobo"
    assets="${ROBOTWIN_ASSET_CACHE:-$base/robotwin_assets}"
    python scripts/fetch_assets.py "$assets" --workers "${ASSET_WORKERS:-12}"
    if [[ ! -e "$root/assets" ]]; then ln -s "$assets/assets" "$root/assets"; fi
    (cd "$root" && "$envdir/bin/python" script/update_embodiment_config_path.py)
fi
