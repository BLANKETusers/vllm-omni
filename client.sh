#!/usr/bin/env bash
set -euo pipefail
model=$1
port=$2
out=$3
here=$(cd "$(dirname "$0")" && pwd)
for concurrency in 1 8; do
    if [[ "$concurrency" == 1 ]]; then
        n=20
        dest="$out/c1"
    else
        n=160
        dest="$out"
    fi
    mkdir -p "$dest"
    vllm bench serve --omni --host 127.0.0.1 --port "$port" --model "$model" \
        --dataset-name random --tokenizer gpt2 --endpoint /v1/images/generations \
        --random-input-len 8 --random-output-len 1 --random-range-ratio 0 \
        --percentile-metrics e2el --extra-body '{"width":1024,"height":1024,"true_cfg_scale":1.0}' \
        --max-concurrency "$concurrency" --num-prompts "$n" --request-rate inf --num-warmups 8 \
        --save-result --result-dir "$dest" --result-filename bench.json
done
if [[ "${4:-}" == --bench-only ]]; then
    exit 0
fi
python "$here/prompts.py" "$model" "$port" "$out"
python "$here/extra.py" "$model" "$port" "$out"
