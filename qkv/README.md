# Cached QKV preparation on Qwen-Image-2.1

## Sources and scope

| Directory | Source | Change |
| --- | --- | --- |
| prbase | [9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399](https://github.com/vllm-project/vllm-omni/commit/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399) | Upstream merge base |
| prhead | [3a84b4db1839589c4f1cac7338998608bb7433a2](https://github.com/BLANKETusers/vllm-omni/commit/3a84b4db1839589c4f1cac7338998608bb7433a2) | Broadcast modulation only |
| next13485 | [2e1b5d67102d6b8294f603645d8abdc8f550a3b2](https://github.com/BLANKETusers/vllm-omni/commit/2e1b5d67102d6b8294f603645d8abdc8f550a3b2) | Broadcast plus fused QKV preparation |

Each server used its own source tree. The four changed files in the last tree matched the committed files by SHA-256. The [earlier experiment](../README.md) used another card of the same model and is excluded from these results.

The [Turbo single-device test](https://github.com/vllm-project/vllm-omni/blob/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399/tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json#L18-L50) specifies 1024×1024 generation with the native eight steps, true CFG scale 1 and one execution slot. All timed requests used BF16, TP=1, no sequence parallelism, regional torch.compile and no decode CUDA graphs. There was one NVIDIA L20X (143771 MiB, SM90), driver 570.133.20, vLLM 0.36.0, PyTorch 2.14.0+cu130, Triton 3.8.0, Transformers 5.22.0, Diffusers 0.42.1, fa3-fwd 0.0.3 and TorchMetrics 1.9.0. An older editable package reported vLLM-Omni 0.34.0.dev0 in the startup warning. The working directory and PYTHONPATH selected the measured code. All three versions shared local checkpoints, tokenizer assets and compiler cache directories. The Hub cache identifies Turbo `fc13ba1986fcb905854dc8de2f52eee395f49b5b` and standard `790c92633540aa0cb11d9abf19eb46d861714758`. All 11 weight shards matched the SHA-256 values in local download metadata. The standard checkpoint also contained a processor/config.json without download metadata. Its digest is recorded with the other files. Device clocks were unlocked. Times are local to the host (UTC+8).

## Serving measurements

| Clients | Version | Mean E2E (ms) | Requests/s | Mean P99 (ms) | Mean peak memory (MB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Base | 973.65 | 1.01916 | 987.63 | 33646.8 |
| 1 | Row only | 970.10 | 1.02252 | 985.69 | 33622.8 |
| 1 | Proposed | 947.43 | 1.04694 | 962.15 | 33652.1 |
| 8 | Base | 7492.56 | 1.04329 | 7695.48 | 33650.0 |
| 8 | Row only | 7453.72 | 1.04885 | 7659.52 | 33626.0 |
| 8 | Proposed | 7299.64 | 1.07090 | 7488.82 | 33655.3 |

At C8 the proposed head changed mean E2E by -2.57% and throughput by +2.65% vs base. Relative to row broadcast alone the changes were -2.07% and +2.10%. All three rounds improved in both metrics against both earlier revisions. The proposed C8 mean peak memory was 29.3 MB higher than row-only and 5.3 MB higher than base. The base and proposed mean queue waits were 6450.58 and 6285.24 ms. Stage generation averaged 1012.10 and 985.63 ms. Clocks were unlocked. Results may vary across devices.

| Clients | Round | Base → row only → proposed E2E (ms) | Base → row only → proposed requests/s |
| ---: | ---: | --- | --- |
| 1 | 1 | 973.92 → 969.63 → 952.98 | 1.01856 → 1.02315 → 1.04064 |
| 1 | 2 | 973.21 → 968.40 → 943.40 | 1.01942 → 1.02432 → 1.05144 |
| 1 | 3 | 973.81 → 972.28 → 945.90 | 1.01950 → 1.02009 → 1.04873 |
| 8 | 1 | 7501.99 → 7462.89 → 7306.83 | 1.04196 → 1.04757 → 1.06984 |
| 8 | 2 | 7473.53 → 7457.88 → 7293.87 | 1.04594 → 1.04821 → 1.07175 |
| 8 | 3 | 7502.14 → 7440.38 → 7298.23 | 1.04197 → 1.05076 → 1.07110 |

Each cell in the first table is a mean of three run-level metrics. For each revision and round the C1 JSON is in `<round>/<version>/c1/bench.json` and the C8 JSON in `<round>/<version>/bench.json`. The averages give equal weight to each round. Mean P99 averages the three reported percentiles. [summarize.py](summarize.py) checks workload identity, failures, cancellations and timeouts, recomputes latency from the individual requests, and checks the count divided by the measured duration. Run `python summarize.py` to reproduce [summary.json](summary.json), including queue and generation statistics and unrounded changes for each comparison.

## Sample checks

All 13 proposed PNGs matched row-only byte for byte on this setup. Against base, 9 seeded Turbo generations and 2 edits had minimum RGBA SSIM 0.996146, minimum PSNR 41.462 dB and maximum normalized alpha MAE 0.000387. All 11 differed at pixel level from base. The standard model's [0.99 / 40 dB defaults](https://github.com/vllm-project/vllm-omni/blob/9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399/tests/e2e/accuracy/qwen_image_21/thresholds.json) are reference values for Turbo. With the standard checkpoint, one 50-step generation and one edit gave SSIM / PSNR of 0.997951 / 49.33 dB and 0.999503 / 53.27 dB vs base.

The [Turbo results](metrics.json) compare full RGBA images using the repository helper. The first eight calls used seeds 42 to 49 and ran concurrently. The last generation and both edits used seed 42. The [standard model results](standard/metrics.json) cover one generation and one edit at 50 explicit steps with true CFG scale 1. For Turbo the inputs were the archived [boat](../prbase/0.png) and [lighthouse](../prbase/4.png). The standard edit used the same boat. Similarity is relative to the two earlier implementations. No independent Diffusers run or throughput test of the standard model or editing is included.

## Reproduction

Set EVIDENCE to the absolute path of the directory containing this README. Run the following from each matching source checkout on the same GPU, stopping the preceding service first. Change MODEL to the corresponding checkpoint when running the 50-step checks.

```bash
export MODEL=/path/to/Qwen-Image-2.1-Turbo
export PORT=8000
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
unset DIFFUSION_ATTENTION_BACKEND TORCHINDUCTOR_MULTI_KERNEL TORCHINDUCTOR_DISABLE_MULTI_KERNEL_CACHE
vllm serve "$MODEL" --omni --host 127.0.0.1 --port "$PORT" \
  --vae-fast-path channels_last --diffusion-attention-backend FLASH_ATTN \
  --max-num-seqs 1 --no-enable-cuda-graph-decode
```

In a second terminal in the same environment, set MODEL and PORT as above. Use a fresh output root and set ROUND and VERSION to the appropriate row in the following schedule. Start a fresh server for each entry, allow startup to complete and issue one client command. Each server handles C1 then C8 with 8 warmup requests per concurrency and no request-rate limit. R1 includes sample generation after timing. The exploratory variant with scalar promotion to FP64 ran separately and contributes no reported results.

| ROUND | First | Second | Third |
| --- | --- | --- | --- |
| r1 | prhead | next13485 | prbase |
| r2 | prbase | prhead | next13485 |
| r3 | next13485 | prbase | prhead |

```bash
export RUNS=/tmp/qwen21-qkv
out="$RUNS/$ROUND/$VERSION"
bash "$EVIDENCE/../client.sh" "$MODEL" "$PORT" "$out" --bench-only
if [ "$ROUND" = r1 ]; then
    python "$EVIDENCE/../prompts.py" "$MODEL" "$PORT" "$out"
    python "$EVIDENCE/extra.py" "$MODEL" "$PORT" "$out"
fi
```

With MODEL pointing to the standard checkpoint, use one fresh server per version in the order prhead, next13485, prbase.

```bash
out="$RUNS/standard/$VERSION"
mkdir -p "$out"
python "$EVIDENCE/standard.py" "$MODEL" "$PORT" "$out"
```

Recompute the comparisons from the Omni checkout in the same Python environment. For a fresh run replace the last argument to each compare command with the corresponding directory under RUNS and copy summarize.py into RUNS before running it.

```bash
python "$EVIDENCE/compare.py" "$EVIDENCE/r1"
python "$EVIDENCE/compare.py" "$EVIDENCE/standard"
python "$EVIDENCE/summarize.py"
```

## Compiled block diagnostic

The row-broadcast inputs match dense selection exactly. The output of a compiled block can still differ. On the proposed revision a separate full-graph CUDA probe used the repository test's TP stub and Torch SDPA fixture, synthetic weights, batch 1, 4,096 target tokens, 16 prefix tokens and 32 heads of width 128. It checked that cached K/V were unchanged and compared the block output for four single-row tensors with dense contiguous copies.

The [strict equality probe](probe_block_exact.py) **failed** at zero tolerance on 1,694,757 of 16,777,216 output elements (10.1%). The maximum absolute difference was 0.03125. This is a diagnostic of two layouts on one revision. It is separate from the QKV comparison and the seeded image pairs. The [matched probe](block_results.json) on row-only and fused QKV produced identical SHA-256 hashes across revisions for each layout. The dense and broadcast layouts had different hashes within each revision. Both revisions gave the same relative L2 difference of 0.001133. This layout difference was already present before QKV fusion.

Run explicitly from the appropriate Omni checkout. EVIDENCE points at this directory. The last command deliberately tests the stricter hypothesis of bitwise identity and is expected to fail on the measured setup.

```bash
python -m pytest -q "$EVIDENCE/../test_graph_fallback.py"
python -m pytest -q -s "$EVIDENCE/block_diagnostics.py"
python -m pytest -q "$EVIDENCE/probe_block_exact.py"
```

## Regional decode regression

The [test-only follow-up](https://github.com/BLANKETusers/vllm-omni/commit/529e53ed0b5ee604f54c4cf815de7fbc79b0b8ff) compares the output of one regionally compiled block on cached decode with the forced-eager output before the final projection. We used the same small seeded fixture (4 target tokens, 2 heads of width 8) for both modes. The model test ran on a single L20X. Run from the test-only revision with EVIDENCE pointing to this directory.

```bash
python -m pytest -q tests/diffusion/models/qwen_image_21/test_block_kv_cache_recompile.py::test_compiled_cuda_decode_matches_eager --run-level core_model
python -m pytest -q -s "$EVIDENCE/measure_decode.py" "$EVIDENCE/controls.py"
```

The weight standard deviation of 0.05 in the original fixture made a missing second gate difficult to detect after BF16 rounding. The new test uses 0.2 for both models and compares outputs with rtol and atol of 0.01. Both modes passed six modulation rows into prefill. At decode forced eager passed four rows and regional compilation passed one. Across the 64 output elements the measured maximum absolute error was 0.005859375 and relative L2 error was 0.005047. The eager outputs for dense and broadcast matched exactly. The [measurement script](measure_decode.py) prints row shapes and pairwise errors in the order dense, broadcast, compiled.

The [negative controls](controls.py) bypass one modulation component at a time on the compiled decode path. Each run caused the regression assertion to fail as expected.

| Bypassed component | Elements outside tolerance (of 64) | Maximum absolute error |
| --- | ---: | ---: |
| Attention scale set to 1 | 11 | 0.021484375 |
| Attention gate set to 0 | 47 | 0.119140625 |
| MLP scale set to 1 | 32 | 0.08251953125 |
| MLP gate set to 0 | 46 | 0.390625 |

This test and the large synthetic layout comparison above use different input sizes and references. No serving or checkpoint code changed in the follow-up.

## Checkpoint identity

[File digests](checkpoints.json) are from a read-only scan after the timed trials. Run `python checkpoints.py /path/to/Qwen-Image-2.1 /path/to/Qwen-Image-2.1-Turbo` with Python 3.11+ to regenerate. A null metadata match indicates no local Hub download record.
