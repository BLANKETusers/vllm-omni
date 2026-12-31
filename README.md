# Qwen-Image-2.1 cached CUDA decode measurements

## Run identity

- Upstream [base](https://github.com/vllm-project/vllm-omni/commit/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399) `9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399` in `prbase`.
- Fork [candidate](https://github.com/BLANKETusers/vllm-omni/commit/3a84b4db1839589c4f1cac7338998608bb7433a2) `3a84b4db1839589c4f1cac7338998608bb7433a2` in `prhead`. A clean base archive plus the candidate patch produced the two candidate source files. Their SHA-256 digests were checked against the committed versions.
- [Repository workload](https://github.com/vllm-project/vllm-omni/blob/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399/tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json#L18-L50), text-to-image only. One physical NVIDIA L20X (143771 MiB, SM90), driver 570.133.20, vLLM 0.36.0, PyTorch 2.14.0+cu130, Triton 3.8.0, Transformers 5.22.0, Diffusers 0.42.1, fa3-fwd 0.0.3, TorchMetrics 1.9.0. An older editable vLLM-Omni installation reported 0.34.0.dev0 in a version warning. Working directory and PYTHONPATH selected the pinned source trees.
- Both servers read the same local Qwen-Image-2.1-Turbo checkpoint. Hub revision unknown. SHA-256 of model_index.json was `97e2febeb19d93cb41fa44807cde8bd42757950b5dffeacdb0331fb2d390cf20` and transformer/config.json was `2c567038ca190824728844b8d06d94ae02360e668707afd9734e789a7eb58ce3`.
- Single device, TP=1, BF16, native 8 steps, true CFG scale 1, 1024×1024. One server slot. Regional compilation was logged for 32 repeated blocks on each run. The same L20X served all three pairs, with one fresh server per side, shared compiler cache directories and unlocked clocks. Round 1 ran earlier on the same day. The two additional rounds ran consecutively with the same source trees and model. Artifact dates are in UTC+8.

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

The first pair includes seeded sample requests **after** both timed workloads. The next two pairs repeat only the timed workloads. After finishing round 1, start a fresh server for each command below on the same assigned GPU. Reverse the order in round 2 and restore the original order in round 3.

```bash
# Round 2
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/r2/prhead" --bench-only
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/r2/prbase" --bench-only
# Round 3
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/r3/prbase" --bench-only
bash "$EVIDENCE/client.sh" "$MODEL" "$PORT" "$RUNS/r3/prhead" --bench-only
```

Run `python "$EVIDENCE/summarize.py"` on the archived files. To summarize a fresh run, copy that script into the root of the new run directory and run it there. The script checks counts, image size, endpoint, input length and per-request metrics. It recomputes mean latency from request latencies and throughput from successful requests divided by benchmark duration.

## Turbo serving across three rounds

All comparisons below show base → candidate unless the column explicitly specifies execution order. Each run completed all measured requests. Measurements cover 60 C1 and 480 C8 requests per revision. Warmups and quality samples are excluded.

| Concurrency | Requests per side per round | Mean E2E (ms) | Mean requests/s | Mean of P99s (ms) | Mean peak memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 | 993.06 → 985.92 (-0.72%) | 0.99867 → 1.00608 (+0.74%) | 1005.72 → 998.78 | 33646.8 → 33622.8 |
| 8 | 160 | 7618.47 → 7559.78 (-0.77%) | 1.02605 → 1.03409 (+0.78%) | 7823.10 → 7766.12 | 33650.0 → 33626.0 |

These are unweighted arithmetic means of three rounds on each side. The changes in parentheses are computed from the two unrounded means. P99 is averaged across the three per-run P99s. The memory column uses the benchmark’s mean_peak_memory_mb.

| Concurrency | Range of mean E2E (ms) | Range of requests/s | Paired E2E changes (R1, R2, R3) | Paired throughput changes |
| --- | --- | --- | --- | --- |
| 1 | 989.95–997.22 → 984.98–986.77 | 0.99342–1.00251 → 1.00571–1.00668 | -0.40%, -1.23%, -0.53% | +0.33%, +1.33%, +0.56% |
| 8 | 7608.66–7632.55 → 7550.81–7568.42 | 1.02415–1.02747 → 1.03303–1.03527 | -0.95%, -0.60%, -0.76% | +0.96%, +0.63%, +0.76% |

C8 latency decreased and throughput increased in all three pairs, including the reverse order. The effect is under 1% on this GPU and may vary on other hardware. The H100 CI numbers and the production defaults have not changed.

### Individual rounds

| Round | Run order | Concurrency | Raw records | Mean E2E (ms) | Requests/s | P99 (ms) | Mean peak memory (MB) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | base → PR | 1 | [Base](prbase/c1/bench.json) · [PR](prhead/c1/bench.json) | 989.95 → 985.99 | 1.00251 → 1.00585 | 1006.70 → 997.14 | 33646.8 → 33622.8 |
| 2 | PR → base | 1 | [Base](r2/prbase/c1/bench.json) · [PR](r2/prhead/c1/bench.json) | 997.22 → 984.98 | 0.99342 → 1.00668 | 1005.78 → 997.07 | 33646.8 → 33622.8 |
| 3 | base → PR | 1 | [Base](r3/prbase/c1/bench.json) · [PR](r3/prhead/c1/bench.json) | 991.99 → 986.77 | 1.00008 → 1.00571 | 1004.68 → 1002.13 | 33646.8 → 33622.8 |
| 1 | base → PR | 8 | [Base](prbase/bench.json) · [PR](prhead/bench.json) | 7632.55 → 7560.12 | 1.02415 → 1.03398 | 7839.39 → 7758.21 | 33650.0 → 33626.0 |
| 2 | PR → base | 8 | [Base](r2/prbase/bench.json) · [PR](r2/prhead/bench.json) | 7614.20 → 7568.42 | 1.02653 → 1.03303 | 7822.79 → 7792.89 | 33650.0 → 33626.0 |
| 3 | base → PR | 8 | [Base](r3/prbase/bench.json) · [PR](r3/prhead/bench.json) | 7608.66 → 7550.81 | 1.02747 → 1.03527 | 7807.13 → 7747.26 | 33650.0 → 33626.0 |

[Computed metrics](summary.json) and [validation script](summarize.py). The per-round percentages are 100 × (candidate / base − 1). Each pair uses the same request count, warmup and image dimensions.

### Stage breakdown

Each cell shows mean / P50 / P100 in milliseconds for the same measured population. The raw fields are request_latencies_s, pipeline_timings.queue_wait_ms and stage_gen_time_ms. This benchmark reports one stage and does not split postprocessing or response encoding out separately.

| Round | Concurrency | Side | Request E2E | queue_wait_ms | stage_gen_time_ms |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 | 1 | base | 989.95 / 990.69 / 1008.01 | 0.42 / 0.42 / 0.52 | 958.98 / 959.07 / 970.67 |
| 1 | 1 | PR | 985.99 / 986.96 / 997.33 | 0.42 / 0.41 / 0.55 | 954.56 / 955.22 / 965.24 |
| 2 | 1 | base | 997.22 / 998.96 / 1005.94 | 0.43 / 0.41 / 0.68 | 963.61 / 963.69 / 972.43 |
| 2 | 1 | PR | 984.98 / 984.67 / 997.62 | 0.46 / 0.45 / 1.10 | 955.10 / 954.98 / 966.05 |
| 3 | 1 | base | 991.99 / 992.28 / 1005.96 | 0.42 / 0.42 / 0.51 | 961.54 / 962.40 / 974.48 |
| 3 | 1 | PR | 986.77 / 988.07 / 1003.96 | 0.43 / 0.42 / 0.55 | 955.57 / 955.95 / 964.84 |
| 1 | 8 | base | 7632.55 / 7806.75 / 7845.67 | 6569.97 / 6742.00 / 6775.34 | 1031.87 / 1032.48 / 1045.55 |
| 1 | 8 | PR | 7560.12 / 7728.88 / 7761.63 | 6508.02 / 6676.19 / 6706.79 | 1021.80 / 1022.67 / 1033.81 |
| 2 | 8 | base | 7614.20 / 7786.57 / 7823.27 | 6552.36 / 6724.40 / 6762.42 | 1029.98 / 1029.91 / 1049.98 |
| 2 | 8 | PR | 7568.42 / 7734.16 / 7799.36 | 6515.17 / 6681.58 / 6737.05 | 1023.20 / 1023.22 / 1034.29 |
| 3 | 8 | base | 7608.66 / 7777.26 / 7811.61 | 6550.31 / 6718.99 / 6747.94 | 1028.57 / 1029.26 / 1040.38 |
| 3 | 8 | PR | 7550.81 / 7721.10 / 7748.78 | 6501.28 / 6671.48 / 6698.54 | 1020.55 / 1021.26 / 1033.14 |

C8 mean queue wait was 6557.54 → 6508.16 ms and mean stage generation was 1030.14 → 1021.85 ms. The single serving slot queues most concurrent requests. The endpoint measures overall serving behavior and cannot isolate individual kernels.

## Additional graph fallback check

After the final timing run, [test_graph_fallback.py](test_graph_fallback.py) passed on the same L20X. Run it from the candidate checkout with the evidence directory outside the checkout.

```bash
PYTHONPATH="$PWD:${PYTHONPATH:-}" python -m pytest -q "$EVIDENCE/test_graph_fallback.py"
```

This standalone check uses the candidate's tiny CUDA transformer and fixtures. It constructs the model with graph decode enabled, forces the graph manager to return `None` once, and checks the normal forward path on the actual GPU. Prefill must retain six rows, and all four modulation tensors must retain four rows during cached decode and match the reference values exactly. This exercises fallback, without testing real graph capture or replay. It is separate from the 359-test run and the published PR diff.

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
