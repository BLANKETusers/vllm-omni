#!/bin/bash
set -eo pipefail
: "${CUDA_VISIBLE_DEVICES:?GPU allocation required}"
here=$(dirname "$(readlink -f "$0")")
root=$(dirname "$here")
out="$here/run_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
echo "$out" > "$here/latest"
export HUNYUAN_IMAGE3_MODEL=${HUNYUAN_IMAGE3_MODEL:?Set the path to the pinned snapshot}
export LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export HF_HOME="${HF_HOME:?Set the path to the prepared model cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$(mktemp -d /tmp/pr10920-triton-XXXXXXXX)
exec >> "$out/summary.log" 2>&1
echo "UTC=$(date -u -Iseconds) devices=$CUDA_VISIBLE_DEVICES"
[[ $(git -C "$root/moe-current" rev-parse HEAD) == 77c2e63ac74b51e1833bffdf55c90404be8437ac ]]
[[ $(git -C "$root/moe-current-base" rev-parse HEAD) == 2e5f76165c4239f02e345430e63ccf2dfa2e52a1 ]]
rc=0
cd "$root/moe-current"
export PYTHONPATH="$PWD"
if "$root/moe-venv/bin/python" -m pytest -q -o addopts= -p no:cacheprovider --disable-warnings --junitxml="$out/gpu-unit.xml" tests/diffusion/lora/test_lora_manager.py -k hunyuan_image3_peft_qkv_forward > "$out/gpu-unit.log" 2>&1; then
  echo "PASS CUDA QKV tests"
else
  echo "FAIL CUDA QKV tests"; tail -20 "$out/gpu-unit.log"; rc=1
fi
for arm in candidate-opt-in upstream-default candidate-default upstream-repeat; do
  case "$arm" in upstream-*) src="$root/moe-current-base";; *) src="$root/moe-current";; esac
  cd "$src"; export PYTHONPATH="$src"
  echo "$(date -u -Iseconds) start $arm $(git rev-parse HEAD)"
  if "$root/moe-venv/bin/python" -u "$here/arm.py" "$arm" "$out/$arm" > "$out/$arm.log" 2>&1; then
    echo "PASS $arm"
  else
    echo "FAIL $arm"; tail -35 "$out/$arm.log"; rc=1
  fi
done
"$root/moe-venv/bin/python" "$here/compare.py" "$out" || rc=1
echo "exit=$rc"; exit $rc
