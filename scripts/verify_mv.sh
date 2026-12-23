#!/usr/bin/env bash
# Exercise training, resume, evaluation, and inference for one configuration.
set -euo pipefail
if [[ $# != 4 && $# != 5 ]]; then
  echo "Usage: $0 MODEL STAGE VIEWS OUTPUT_ROOT [DATA_ROOT]" >&2
  exit 2
fi
model=$1
stage=$2
views=$3
out="$4/$model/stage$stage/mv$views"
runner="$(dirname "${BASH_SOURCE[0]}")/mv.sh"
common=(--stage "$stage" --views "$views" --out "$out")
if [[ $# == 5 ]]; then common+=(--root "$5"); fi
mkdir -p "$out"
init=()
if [[ -n ${MV_RAE:-} ]]; then init+=(--rae "$MV_RAE"); fi
if [[ -n ${MV_SEED:-} ]]; then init+=(--seed "$MV_SEED"); fi
"$runner" "$model" train "${common[@]}" --steps 1 "${init[@]}"
common+=(--checkpoint "$out/last.pt")
"$runner" "$model" train "${common[@]}" --steps 2
for command in val test infer; do
  "$runner" "$model" "$command" "${common[@]}" --limit 1
done
codes=${UNI3D_CODES:-$(cd "$(dirname "$runner")/../.." && pwd)}
"${THREEDRAE_PYTHON:-$codes/3DRAE/.venv/bin/python}" -B "$(dirname "$runner")/check_mv.py" "$out"
