# HunyuanImage-3.0 AR rotary verification on Ascend A2

This directory contains the December 11, 2026 A/B evidence for vLLM-Omni #11295 (shared per-forward rotary factors) and #11309 (packed Q/K on top of #11295).

| Arm | Omni source revision |
|---|---|
| Stock (including two independent calibrations) | `dda822f4a7e1839b34abc09a2cbb4dbee07ee7eb` |
| Shared factors | `36c7a70925fad899b8e12de867bd35c639d52d8a` |
| Shared factors plus packed rotation | `c0ef58ae0e392e172b882590c01ca6ea0578dabd` |

## Workload

The original HunyuanImage-3.0-Instruct BF16 checkpoint revision is `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`. Four Ascend 910B1 devices participate in TP4. The deploy profile sets an eager AR-only stage, a 4,096-token context, eight sequences, a 2,048-token admission limit, and disables prefix caching and image inputs. The fixed-admission helper submits eight equivalent requests together. Each engine run serves the same eight text prompts, then a separate held-out prompt. The requested generation length is exactly 32 tokens per request, with greedy sampling, seed 42 and EOS ignored. See [inputs.json](inputs.json) for the prompts, formatted checkpoint inputs, and input token IDs.

Each arm starts a new engine. The first two batches warm the engine and the next three time the entire offline `Omni.generate` call. Throughput is generated tokens divided by wall time, including prefill, decode and returning the offline result. The per-engine result is the median of the three timed batches. A/A uses two independently loaded stock engines. All runs use the same NPU allocation. Pairs 1 and 3 run stock, shared, packed in that order. Pair 2 runs the three arms in reverse order. Other Hunyuan PR evaluations share the reservation and occur between those groups.

## Data and validation

- [summary.json](summary.json) records per-arm identity, observed throughput, A/A output agreement and all three pairwise comparisons. Both the median paired change and change between arm medians are shown. The frozen [campaign criterion](https://github.com/InferMatrixLab/InferRSI/issues/775) requires token equality, all three paired increments positive, and the gain between medians to exceed the larger of 1% and baseline peak-to-peak spread relative to its median. Three matched trials describe this workload and hardware.
- [trials](trials/) contains timing samples, every returned output token sequence (all five batches), held-out output IDs, source SHAs and device IDs.
- [responses](responses/) contains text returned directly by the API in the last batch and the held-out generation of the instrumented later runs. Text extraction executes after the timed loop. The parity check compares all returned text strings against the recorded baseline, keyed by prompt input IDs.
- [outputs](outputs/) shows texts decoded from each trial's actual token IDs with the pinned tokenizer. This also covers initial trials whose harness recorded token IDs only. Each trial keeps every distinct token sequence per prompt. The reference check uses all sequences, including warmups.
- [environment.txt](environment.txt) reports the runtime, Ascend plugin and driver versions. [ar-tp4.yaml](ar-tp4.yaml) is the exact service profile.
- [95-cpu.log](95-cpu.log) and [09-cpu.log](09-cpu.log) report the per-head regression suites. The [independent CPU operator sweep](independent-operator/) compared both Q and K against stock in 108 cells per revision, including FP32, FP16, BF16, three Q/K head layouts and spatial positions; all raw-byte digests match. The matching hook logs were generated against each changed-file set. Both changes also merged cleanly onto upstream main `a557b9b18a3b1690ec0472fedfcc6ae4de60d5c2` in separate, local-only synthetic merges. The same 6 and 18 CPU cases passed in those merges; see the per-arm main-integration logs. [compile_probe.py](compile_probe.py) checks CPU Dynamo full-graph capture with its eager backend against ordinary eager execution on component inputs.

An additional [NVIDIA L20X component run](cuda-evidence/) tested both candidate SHAs against stock in 12 configurations each. All Q/K/V arrays matched stock bytes for FP16, BF16, and FP32 across text/spatial positions and one- and 13-token inputs. Each NPZ archive contains raw uint8 views. This check uses eager execution with PyTorch 2.14.0+cu130 and covers rotary arithmetic only.

## Reproduce

1. Use the service profile in this directory on an isolated four-device A2 allocation. Install the versions in `environment.txt`, including the Ascend batch-invariant operators from CANN 9.3.0. Set the corresponding `ASCEND_OPP_PATH`, `ASCEND_CUSTOM_OPP_PATH`, and operator library paths for the installation.
2. For each row above, put that Omni checkout first on `PYTHONPATH`. Use the same checkpoint directory in every arm. Start a new Python process for every arm and retain the JSON, SHA and visible device list. Run both independent stock calibrations first.

```bash
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 VLLM_BATCH_INVARIANT=1
export VLLM_OMNI_TARGET_DEVICE=npu VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python stage_fixed_with_text.py --model "$MODEL_PATH" --deploy ar-tp4.yaml --out "$TRIAL_NAME.json"
```

3. The original data can be rechecked without an accelerator from this directory with `python compare.py`. To render observed token IDs into text again, load the matching Omni environment and run `python render.py . "$MODEL_PATH"`.

The performance and quality scope is text-only offline AR, using the stated checkpoint and topology. It excludes DiT image generation, online serving and alternative hardware or parallel configurations.
