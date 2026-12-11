#!/usr/bin/env bash
set -eo pipefail
root=/dataset/home/z00897794/experiments/omni-5pr-20261211
envroot=/dataset/home/z00897794/experiments/vae-tile-rfc10537-a2/env034
source "$envroot/Ascend/cann/set_env.sh"
if [[ -f "$envroot/Ascend/nnal/atb/set_env.sh" ]]; then source "$envroot/Ascend/nnal/atb/set_env.sh"; fi
export PATH="$envroot/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$root/pr4-final-check"
export PYTHONPATH="$PWD:$root/pr4-a2/runtime/vllm-0.35.0:$root/pr4-a2/runtime/torch214:$root/pr4-a2/runtime/ascend-cb2874824073a0753210c296e581c5d89b1ddbd9:$PYTHONPATH"
test -n "$ASCEND_RT_VISIBLE_DEVICES"
out="$root/pr4-a2/$(git rev-parse HEAD)"
mkdir -p "$out"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$root/pr4-a2/two_rank.py" "$out/two-rank"
