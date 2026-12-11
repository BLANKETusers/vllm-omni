#!/usr/bin/env bash
set -eo pipefail
area=/dataset/home/z00897794/experiments/omni-5pr-20261211
envroot=/dataset/home/z00897794/experiments/vae-tile-rfc10537-a2/env034
source "$envroot/Ascend/cann/set_env.sh"
if [[ -f "$envroot/Ascend/nnal/atb/set_env.sh" ]]; then source "$envroot/Ascend/nnal/atb/set_env.sh"; fi
export PATH="$envroot/venv/bin:$PATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -n "$ASCEND_RT_VISIBLE_DEVICES"
export HUNYUAN_CKPT=/dataset/models/HunyuanImage-3.0-Instruct-2ec2c78
out=$area/component-a2/weights-$1
mkdir -p "$out"
for variant in upstream-check "$2"; do
    cd "$area/$variant"
    test -z "$(git status --porcelain -uno)"
    if [[ "$variant" != upstream-check ]]; then test "$(git rev-parse HEAD)" = "$1"; fi
    PYTHONPATH="$PWD:$envroot/src/vllm-ascend:$PYTHONPATH" python -u "$area/component-a2/checkpoint.py" "$out" "$variant"
done
