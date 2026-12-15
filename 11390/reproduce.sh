#!/bin/bash
set -eo pipefail
paired_trial_dir=$(cd "$(dirname "$0")" && pwd)
cd "$paired_trial_dir"
: "${OMNI_REPO:?absolute path to clean checkout}" "${CHECKPOINT:?absolute model path}" "${OUT:?new output path}"
test -n "$ASCEND_RT_VISIBLE_DEVICES"
test "$(git -C "$OMNI_REPO" rev-parse HEAD)" = "$(cat candidate.sha)"
test -z "$(git -C "$OMNI_REPO" status --porcelain)"
mkdir "$OUT"
export PYTHONPATH="$OMNI_REPO:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_TARGET_DEVICE=npu
export HCCL_CONNECT_TIMEOUT=120 HCCL_NPU_SOCKET_PORT_RANGE=auto HF_HUB_OFFLINE=1
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 VLLM_BATCH_INVARIANT=1
unset AR_REVIEW_FORCE_EAGER AR_REVIEW_REPLAY_EVENTS
for name in A1 B1 check B2 A2 A3 B3; do
    case "$name" in
      A*) deploy="$paired_trial_dir/stock.yaml" ;;
      *) deploy="$OMNI_REPO/vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml" ;;
    esac
    echo "$name $(date -Is)"
    git -C "$OMNI_REPO" rev-parse HEAD > "$OUT/$name.sha"
    (
    trial=stage_fixed_with_text.py
    if [[ "$name" == check ]];then
      export PYTHONPATH="$paired_trial_dir/replay-hook:$PYTHONPATH" AR_REVIEW_REPLAY_EVENTS="$OUT/check.events"
      mkdir "$AR_REVIEW_REPLAY_EVENTS"
      trial=replay-diagnostic.py
    fi
    python -u "$paired_trial_dir/$trial" --model "$CHECKPOINT" --deploy "$deploy" --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1 || { tail -20 "$OUT/$name.log";exit 1; }
    )
    echo "done $name $(date -Is)"
done
cp compare_results.py "$OUT/"
python3 "$OUT/compare_results.py"
