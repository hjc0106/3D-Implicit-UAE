#!/usr/bin/env bash
# Each native dependency stack runs in its own interpreter.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
codes=${UNI3D_CODES:-$(dirname "$root")}
export UNI3D_CODES="$codes" PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  oneworld) python=${ONEWORLD_PYTHON:-$HOME/miniconda3/envs/oneworld/bin/python} ;;
  *) python=${THREEDRAE_PYTHON:-$codes/3DRAE/.venv/bin/python} ;;
esac
exec "$python" -u -m uni3d.multiview "$@"
