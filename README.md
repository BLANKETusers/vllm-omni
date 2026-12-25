# Qwen-Image-2.1 regional compilation regression

See the [stage and latency tables](latency.md) for individual runs, queue times, p50, maxima and memory. All images here are **model-generated diagnostic samples**. [Summary data](summary.json) includes raw record paths by experiment, revision, stage measurements when available, and the number of recompile-limit messages visible in each captured log. The nightly server fixture defers stderr. Its logs did not expose the warning on either revision. Use the separate profiler run for compiler diagnostics. The source checkout, test JSON and server configuration are pinned below. This evidence branch contains no production code changes.

## Turbo nightly reproduction

- [Original test](https://github.com/vllm-project/vllm-omni/blob/6dc01707adfa3a936444a583317f7026bc1bfd2e/tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json#L1-L89) and [Buildkite entry](https://github.com/vllm-project/vllm-omni/blob/6dc01707adfa3a936444a583317f7026bc1bfd2e/.buildkite/cuda/test-nightly.yml#L260-L269). [Public nightly observations](public-nightly.json) link to the H100 logs. Keys use the next day's report date, one day after the scheduled build started.
- [Local raw results](nightly) from the unchanged case. [Dec 23](nightly/9227dfe18), [Dec 24](nightly/a8c368c6d), [pinned main](nightly/6dc01707a) and [patch](nightly/35d92688a). The nightly JSON hash is identical for all revisions. The same L20X ran all four in the order 9227dfe18, 6dc01707a, 35d92688a, a8c368c6d. The H100 mark selects the CUDA case. The local harness reports L20X, so the H100 baseline assertion was omitted.
- Single device, Qwen/Qwen-Image-2.1-Turbo revision `fc13ba1986fcb905854dc8de2f52eee395f49b5b`, BF16, TP1/SP1, native eight-slot schedule, 1024×1024, true CFG scale 1, max_num_seqs 1, FLASH_ATTN, VAE channels_last, regional compile, decode CUDA graphs off, Cache-DiT off. Server process per revision. Both text-to-image and one-image editing have eight warmups per point followed by 20 requests at concurrency 1 and 160 at concurrency 8. The latter has queuing, with one active request on the server.
- Python 3.12, vLLM 0.35.0, torch 2.14.0+cu130, Transformers 5.22.0, Diffusers 0.42.1, cache-dit 1.5.11, driver 570.133.20. Same dependencies across revisions, including before the cache-dit bump. Local checkpoints were already cached. A stale editable install reported 0.34.0.dev0 in vLLM-Omni's version warning. Each run used its own exported source tree first on PYTHONPATH. The transformer, test JSON and runner were checked against Git. Ports vary across runs.
- One sweep per revision. The raw benchmark JSON contains every request latency, peak memory summaries and queue times. Stage profiling was off in this run. A zero denoise field in this output is unmeasured.

```bash
# Use a fresh checkout of each listed SHA with the checkpoint available offline.
export PYTHONPATH="$PWD:$PYTHONPATH"
export BENCHMARK_DIR="$PWD/results"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_LOGS=recompiles
unset DIFFUSION_ATTENTION_BACKEND
python -m pytest -sv tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_qwen_image_21_turbo_vllm_omni.json \
  -m "full_model and diffusion and cuda and H100 and cards_1" --run-level full_model
```

## Independent Turbo profiling and image checks

[Base](turbo/base) and [patch](turbo/patch) were served on the same single L20X, using the configuration above with pipeline profiling enabled. Each directory contains the CLI commands, raw records, generated images, summary and compiler log excerpts. Local model paths are replaced by the public model ID and commands use a fixed example port. Each point has 3 warmups and 6 or 24 timed requests. For stage attribution, use the profiler's `QwenImage21Pipeline.diffuse` plus `queue_wait_ms`. Pipeline durations in raw JSON are seconds and queue wait is milliseconds. Summaries convert both to milliseconds. The remainder includes uninstrumented client and server work. No separate response encoding timer was available. These small runs diagnose the mechanism. Use the larger nightly reproduction for the end-to-end comparison.

| Task | Base output | Patch output | Input and request |
|---|---|---|---|
| Generation | [PNG](turbo/base/seed476.png) | [PNG](turbo/patch/seed476.png) | A red umbrella on a pebble beach at sunrise · seed 476 |
| Editing | [PNG](turbo/base/edit477.png) | [PNG](turbo/patch/edit477.png) | Change the red umbrella to blue and keep the beach unchanged. · seed 477 · [same input PNG](turbo/base/seed476.png) |

These separate requests used `/v1/images/generations` (JSON) and `/v1/images/edits` (multipart, field `image`) with the same model, 1024x1024 size, `true_cfg_scale=1.0` and `response_format=b64_json`. The prompt and seed in the table are literal. Each pair compares decoded 8-bit RGB at the original dimensions with no alignment or resizing. [Pair metrics](turbo/pairs.json) use scikit-image structural_similarity with channel_axis=2 and data_range=255, and PSNR computed from pixel MSE. These are descriptive checks on one example per path. Compiled and eager execution can differ numerically. This does not establish a quality threshold or exact parity.

## Earlier standard model SP4 diagnosis

[Historical records](historical) from one four-L20X allocation, Qwen/Qwen-Image-2.1 revision `790c92633540aa0cb11d9abf19eb46d861714758`, Ulysses 4, NCCL, 512×512, 20 steps, concurrency 1, regional compile, no Cache-DiT. The five source snapshots each started a fresh server and ran two rounds with two warmups and ten timed requests per round. See the commands and compiler traces in each directory. The output images of these earlier benchmark jobs were not saved. These records document the original investigation. They do not measure the final PR head.

| Directory | Meaning |
|---|---|
| pre / post | Parent and merge of #12730 |
| nightly | #23447, which prompted the issue reopening |
| parent / control | Parent and first commit of #12952. The submitted patch and tests have the same stable patch ID. |

## CPU mechanism check

The [24 repository tests](pytest-candidate.txt) passed under the regular pytest fixtures in the GPU allocation. The two new tests fail on base and pass on the patch. [Base output](cpu-tbase.txt) and [patch output](cpu-src.txt) also include an auxiliary [32-layer execution counter](cpu-probe.py.txt) using tiny random weights and a counting backend, with two independent requests. The probe checks actual compiled calls on CPU. The decoded RGB pairs above test the production model. The [None check](none-check.py.txt) and [additional results](cpu-extra.txt) cover the no-cache path and related SP and CFG tests. [Pre-commit](pre-commit.txt) ran on the submitted diff.

To reproduce the isolated CPU checks on a CUDA host without a visible device, put the three linked auxiliary files on an external test path as `test_32probe.py`, `cpu_no_device.py` ([fixture](cpu-fixture.py.txt)) and `test_none35.py`. Copy the PR's `test_block_kv_cache_recompile.py` to that path as `test_cache_control.py` for both revisions. The fixture disables the CUDA capability query. The test's TP stub and Torch SDPA fixture are unchanged.

```bash
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD:$PROBES:$PYTHONPATH"
python -m pytest -o addopts='' --disable-warnings --tb=short -p cpu_no_device \
  --noconftest -s -q "$PROBES/test_cache_control.py" "$PROBES/test_32probe.py"
```
