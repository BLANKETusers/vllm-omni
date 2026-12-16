#!/usr/bin/env bash
# Use inside a GPU allocation with the matching runtime already installed.
set -eo pipefail
: "${OMNI_REPO:?Set OMNI_REPO to the vllm-omni checkout}"
: "${CKPT:?Set CKPT to the absolute path of the HunyuanImage-3.0-Instruct-Distil snapshot}"
: "${CUDA_VISIBLE_DEVICES:?Launch under the GPU scheduler}"
export ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$OMNI_REPO"
export OMNI_SHA=edb4ce10467dfb768b0624b3fcec8770c1651ca0
test "$(git rev-parse HEAD)" = "$OMNI_SHA"
test -f "$CKPT/config.json"
if [ ! -e "$ROOT/observed" ]; then
    mkdir "$ROOT/observed"
    git archive "$OMNI_SHA" vllm_omni pyproject.toml | tar -x -C "$ROOT/observed"
    (cd "$ROOT/observed"; patch -p1 < "$ROOT/observation2.patch")
fi
grep -q PR11860_RUN "$ROOT/observed/vllm_omni/diffusion/vae_tile_runner.py"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_COLOR=0
python -u "$ROOT/servebench.py" "$@"
