#!/usr/bin/env bash
set -eo pipefail
umask 022
exp=/dataset/home/z00897794/experiments/omni-5pr-20261211
src=$exp/pr3-device
out=$exp/pr3-a2/$1
envroot=/dataset/home/z00897794/experiments/vae-tile-rfc10537-a2/env034
mkdir -p "$out"
cd "$src"
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain --untracked-files=no)"
test -n "$ASCEND_RT_VISIBLE_DEVICES"
source "$envroot/Ascend/cann/set_env.sh"
if [[ -f "$envroot/Ascend/nnal/atb/set_env.sh" ]]; then source "$envroot/Ascend/nnal/atb/set_env.sh"; fi
export PATH="$envroot/venv/bin:$PATH"
export PYTHONPATH="$src:$envroot/src/vllm-ascend:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [[ "${2:-all}" != tests ]]; then
    python -u "$exp/pr3-a2/matrix.py" "$out" | tee "$out/matrix.log"
fi
python -m pytest -o addopts="" --noconftest -q tests/diffusion/distributed/test_vae_tile_backend_npu.py tests/diffusion/distributed/test_vae_tile_backend_npu_gates.py tests/diffusion/distributed/test_vae_tile_runner_streams.py | tee "$out/pytest.log"
