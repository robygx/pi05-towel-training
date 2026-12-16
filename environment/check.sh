#!/usr/bin/env bash
# CPU-only by default. The optional GPU test must only use explicitly assigned cards.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
venv=${TOWEL_VENV:-"$root/.venv"}
export PYTHONPATH="$root/code:$root/code/src:$root/code/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == --gpu ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the confirmed free GPU IDs first}"
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    unset JAX_PLATFORMS
else
    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=''
fi
exec "$venv/bin/python" -B "$root/environment/check_env.py" "$@"
