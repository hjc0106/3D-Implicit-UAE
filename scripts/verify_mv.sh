#!/usr/bin/env bash
# Exercise training, resume, evaluation, and inference for one configuration.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: $0 MODEL STAGE VIEWS OUTPUT_ROOT" >&2
  exit 2
fi
model=$1
stage=$2
views=$3
out="$4/$model/stage$stage/mv$views"
runner="$(dirname "${BASH_SOURCE[0]}")/mv.sh"
common=(--stage "$stage" --views "$views" --out "$out")
mkdir -p "$out"
"$runner" "$model" train "${common[@]}" --steps 1
common+=(--checkpoint "$out/last.pt")
"$runner" "$model" train "${common[@]}" --steps 2
for command in val test infer; do
  "$runner" "$model" "$command" "${common[@]}" --limit 1
done
codes=${UNI3D_CODES:-$(cd "$(dirname "$runner")/../.." && pwd)}
"${THREEDRAE_PYTHON:-$codes/3DRAE/.venv/bin/python}" -B "$(dirname "$runner")/check_mv.py" "$out"
