#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export UNI3D_CODES=${UNI3D_CODES:-$(dirname "$repo")}
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  oneworld) py=${ONEWORLD_PYTHON:-$HOME/miniconda3/envs/oneworld/bin/python} ;;
  *) py=${THREEDRAE_PYTHON:-$UNI3D_CODES/3DRAE/.venv/bin/python} ;;
esac
exec "$py" -u -m uni3d.official "$@"
