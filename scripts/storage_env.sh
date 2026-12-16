# Source from the repository root before running uv, pip, npm or Python scripts.
# Read the same paths as the CLI without executing the output as shell code.
_nomos_paths="$(python3 -BS src/nomoswam/storage.py)" || return 1
while IFS= read -r _nomos_setting; do
    if [[ -n "$_nomos_setting" ]]; then
        export "$_nomos_setting"
    fi
done <<< "$_nomos_paths"
unset _nomos_setting _nomos_paths
