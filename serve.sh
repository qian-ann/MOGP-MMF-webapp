#!/usr/bin/env bash
set -euo pipefail
app="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
conda_bin="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_bin" ]]; then
    printf '%s\n' 'Set CONDA_EXE to the host conda executable.' >&2
    exit 1
fi
export PYTHONPATH="$app/..${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
exec "$conda_bin" run --no-capture-output -n "${MOGP_WEBAPP_ENV:-pytorch}" python "$app/app.py" "$@"
