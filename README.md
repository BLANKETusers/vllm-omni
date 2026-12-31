# Qwen-Image-2.1 cached CUDA decode measurements

## Run identity

- Upstream [base](https://github.com/vllm-project/vllm-omni/commit/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399) `9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399` in `prbase`.
- Fork [candidate](https://github.com/BLANKETusers/vllm-omni/commit/3a84b4db1839589c4f1cac7338998608bb7433a2) `3a84b4db1839589c4f1cac7338998608bb7433a2` in `prhead`. A clean base archive plus the candidate patch produced the two candidate source files. Their SHA-256 digests were checked against the committed versions.
- [Repository workload](https://github.com/vllm-project/vllm-omni/blob/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399/tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json#L18-L50), text-to-image only. One physical NVIDIA L20X (143771 MiB, SM90), driver 570.133.20, vLLM 0.36.0, PyTorch 2.14.0+cu130, Triton 3.8.0, Transformers 5.22.0, Diffusers 0.42.1, fa3-fwd 0.0.3, TorchMetrics 1.9.0. An older editable vLLM-Omni installation reported 0.34.0.dev0 in a version warning. Working directory and PYTHONPATH selected the pinned source trees.
- Both servers read the same local Qwen-Image-2.1-Turbo checkpoint. Hub revision unknown. SHA-256 of model_index.json was `97e2febeb19d93cb41fa44807cde8bd42757950b5dffeacdb0331fb2d390cf20` and transformer/config.json was `2c567038ca190824728844b8d06d94ae02360e668707afd9734e789a7eb58ce3`.
- Single device, TP=1, BF16, native 8 steps, true CFG scale 1, 1024×1024. One server slot. Regional compilation was logged for 32 repeated blocks on each run. Independent server processes ran in base → candidate order with shared compiler cache directories and unlocked clocks.

## Reproduction

Run in each source checkout with the same dependencies, checkpoint, tokenizer assets and assigned GPU. Start a fresh server for each revision. The measured runs used different ephemeral localhost ports.

```bash
export MODEL=/path/to/Qwen-Image-2.1-Turbo
export PORT=8000
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset DIFFUSION_ATTENTION_BACKEND TORCHINDUCTOR_MULTI_KERNEL TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE
vllm serve "$MODEL" --omni --host 127.0.0.1 --port "$PORT" \
  --vae-fast-path channels_last --diffusion-attention-backend FLASH_ATTN \
  --max-num-seqs 1 --no-enable-cuda-graph-decode
```

From a second terminal in the same environment set MODEL and PORT as above. Set EVIDENCE to the absolute directory containing these scripts. Use a fresh output root and keep it between runs. Run the corresponding command after the server becomes healthy.

```bash
export RUNS=/tmp/qwen21-comparison
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/prbase"
# Restart with the candidate checkout, then run the second command.
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/prhead"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$EVIDENCE/compare.py" "$RUNS"
```

The client runs C1 then C8 on each server with the benchmark's default seed, 8 warmups each and no rate limit. [client.sh](client.sh) contains the precise benchmark invocation. Compare the saved samples directly with `PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$EVIDENCE/compare.py" "$EVIDENCE"` from the Omni checkout.

## Turbo serving

| Concurrency | Requests per side | Mean E2E (ms) | P99 (ms) | Requests/s | Mean peak memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 | 989.95 → 985.99 | 1006.70 → 997.14 | 1.0025 → 1.0059 | 33646.8 → 33622.8 |
| 8 | 160 | 7632.55 → 7560.12 | 7839.39 → 7758.21 | 1.0241 → 1.0340 | 33650 → 33626 |

One paired run with no failed requests. These small deltas can vary between runs. The peak column uses the benchmark's mean_peak_memory_mb. The raw JSONs include all requests for [C1 base](prbase/c1/bench.json), [C1 candidate](prhead/c1/bench.json), [C8 base](prbase/bench.json) and [C8 candidate](prhead/bench.json).

All values below are mean / P50 / P100 in ms over the corresponding measured population computed from request_latencies_s and request_stage_metrics. The endpoint exposes a single stage. Postprocessing and response encoding are not reported separately.

| Field | C1 base | C1 candidate | C8 base | C8 candidate |
| --- | --- | --- | --- | --- |
| Request E2E | 989.95 / 990.69 / 1008.01 | 985.99 / 986.96 / 997.33 | 7632.55 / 7806.75 / 7845.67 | 7560.12 / 7728.88 / 7761.63 |
| pipeline_timings.queue_wait_ms | 0.42 / 0.42 / 0.52 | 0.42 / 0.41 / 0.55 | 6569.97 / 6742.00 / 6775.34 | 6508.02 / 6676.19 / 6706.79 |
| stage_gen_time_ms | 958.98 / 959.07 / 970.67 | 954.56 / 955.22 / 965.24 | 1031.87 / 1032.48 / 1045.55 | 1021.80 / 1022.67 / 1033.81 |

C8 mean generation dropped by 10.07 ms and mean queue wait by 61.95 ms. A single slot queues most of the eight in-flight requests. Each side produced 160 outputs of 1,048,576 pixels at the same schedule. The only code variable is the modulation change. Queue time is observed separately and the benchmark does not isolate individual GPU kernels.

## Turbo image regression

[Prompts 0–7](prompts.py) used seeds 42–49 concurrently. [Prompt 8 and edits 9–10](extra.py) used seed 42 sequentially. Both edit runs reused the same two original conditioning images [0](prbase/0.png) and [4](prbase/4.png) from the base run. All sample PNGs retain the original response bytes. The [comparison](metrics.json) binds files to each revision by SHA-256 and records RGBA results from the [repository helper](https://github.com/vllm-project/vllm-omni/blob/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399/tests/e2e/accuracy/helpers.py).

All eleven native-to-native pairs cleared the standard model's default reference values of 0.99 SSIM and 40 dB PSNR. Minimum RGBA SSIM was 0.996146 and minimum PSNR was 41.462 dB. Maximum alpha MAE on [0,1] was 0.000387. No pair had identical decoded pixels. These are regression checks against the base server. The full Diffusers reference suite and a calibrated Turbo-specific gate are outside this comparison.

## Shared path on Qwen-Image-2.1

A separate check used the same device, flags and source trees with the local Qwen-Image-2.1 checkpoint, 50 explicit steps and true CFG scale 1. The SHA-256 of model_index.json was `cf1ecd104ea090855d60d8cec0895c1e9d6ee41b2f87e231b678beecd1cf7809` and transformer/config.json was `56ae3281c4e6c2d1aa3658252d187488071815fd79bef15808bb0205fc1a2241`. The Hub revision is unknown.

[Generation 8 and edit 9](standard.py) used seed 42 with the original Turbo base [boat](prbase/0.png) as the edit input. [Per-image results](standard/compare.json) include hashes for all four outputs. A separate 50-step smoke check of Qwen-Image-2.1 under the same flags yielded SSIM / PSNR of 0.997951 / 49.33 dB for one generation and 0.999503 / 53.27 dB for one edit. Both pairs differed at the pixel level. No performance claim is made for the standard model.

To reproduce with the standard checkpoint, run the same server command with MODEL pointing to Qwen-Image-2.1. Run each of the two client commands against its corresponding checkout. Keep the original edit input at "$RUNS/prbase/0.png".

```bash
mkdir -p "$RUNS/standard/prbase" "$RUNS/standard/prhead"
python "$EVIDENCE/standard.py" "$MODEL" "$PORT" "$RUNS/standard/prbase"
# Restart with the candidate checkout.
python "$EVIDENCE/standard.py" "$MODEL" "$PORT" "$RUNS/standard/prhead"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$EVIDENCE/compare_standard.py" "$RUNS/standard"
```
