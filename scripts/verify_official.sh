#!/usr/bin/env bash
# Two-rank native training smoke test. Use a fresh experiment directory.
set -euo pipefail
model=${1:?model}
views=${2:?views}
out=${3:?output directory}
runner="$(dirname "$0")/official.sh"
extra=()
if [[ $# == 4 ]]; then extra=(--root "$4"); fi
run() {
    "$runner" "$model" "$@" --views "$views" --out "$out" "${extra[@]}"
}
train() {
    run train --gpus 2 --vis-every 0 "$@"
}
evaluate() {
    for action in val test infer; do
        run "$action" --stage "$1" --limit 1
    done
}
if [[ $model == 3drae ]]; then
    train --stage 1 --steps 1 --pretrained
    train --stage 1 --steps 2 --resume "$out/stage1/checkpoints/step-00000001.pt" --disc-start 1 --gan-start 1
    run stats --gpus 2 --steps 2
    train --stage 2 --steps 1 --pretrained
    train --stage 2 --steps 2 --resume "$out/stage2/checkpoints/step-00000001.pt"
    evaluate 1
    evaluate 2
elif [[ $model == oneworld ]]; then
    train --stage 1 --steps 1 --pretrained
    train --stage 1 --steps 2 --resume "$out/stage1/final.pt"
    run stats --gpus 2 --steps 2
    train --stage 2 --steps 1 --pretrained
    train --stage 3 --steps 2
    train --stage 4 --steps 5
    for stage in 1 2 3 4; do
        run verify --gpus 2 --stage "$stage" --limit 1
    done
else
    exit 2
fi
codes=${UNI3D_CODES:-$(cd "$(dirname "$runner")/../.." && pwd)}
"${THREEDRAE_PYTHON:-$codes/3DRAE/.venv/bin/python}" -B "$(dirname "$runner")/check_official.py" "$out"
