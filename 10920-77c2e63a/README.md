# HunyuanImage-3.0 routed-expert LoRA on four L20X GPUs

PR [#10920](https://github.com/vllm-project/vllm-omni/pull/10920) compares head `77c2e63ac74b51e1833bffdf55c90404be8437ac` to its merge base `2e5f76165c4239f02e345430e63ccf2dfa2e52a1`. The [timeline](checks/timeline.txt) lists four sequential launches. The three selected [QKV pytest cases](https://github.com/vllm-project/vllm-omni/blob/77c2e63ac74b51e1833bffdf55c90404be8437ac/tests/diffusion/lora/test_lora_manager.py#L2033-L2109) passed on the same host. They use CPU tensors and simulated TP ranks. The wrapper label `PASS CUDA QKV tests` refers only to CUDA visibility.

## Fixture

Each launch calls the [in-tree test function](https://github.com/vllm-project/vllm-omni/blob/77c2e63ac74b51e1833bffdf55c90404be8437ac/tests/e2e/accuracy/test_hunyuan_image3_moe_lora.py) from its own checkout in a fresh process. The [upstream test](https://github.com/vllm-project/vllm-omni/blob/2e5f76165c4239f02e345430e63ccf2dfa2e52a1/tests/e2e/accuracy/test_hunyuan_image3_moe_lora.py) takes no opt-in argument. The [LoRA manager startup logs](checks/manager-dtype.txt) record `torch.bfloat16` on all four CUDA ranks in each launch. Only the message text is retained. This captures the configured precision without tracing every operator. All launches used eager DiT TP4, FLASH_ATTN, `tencent/HunyuanImage-3.0-Instruct` revision `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`, a synthetic rank-8 expert adapter generated with seed 8182, and the prompt “A red ceramic teapot on a wooden table.” Sampling used seed 42, 512×512, two steps and guidance 1.0.

## Original PNGs

| Launch | Base | Expert · scale 1 | Base after request | Reapply | Scale 0 |
|---|---|---|---|---|---|
| [candidate-opt-in](candidate-opt-in/environment.json) | [baseline](candidate-opt-in/baseline.png) | [adapted](candidate-opt-in/adapted.png) | [restored](candidate-opt-in/restored.png) | [repeated](candidate-opt-in/repeated.png) | [zero_scale](candidate-opt-in/zero_scale.png) |
| [upstream-default](upstream-default/environment.json) | [baseline](upstream-default/baseline.png) | [adapted](upstream-default/adapted.png) | [restored](upstream-default/restored.png) | [repeated](upstream-default/repeated.png) | [zero_scale](upstream-default/zero_scale.png) |
| [candidate-default](candidate-default/environment.json) | [baseline](candidate-default/baseline.png) | Rejected as expected | [restored](candidate-default/restored.png) | N/A | N/A |
| [upstream-repeat](upstream-repeat/environment.json) | [baseline](upstream-repeat/baseline.png) | [adapted](upstream-repeat/adapted.png) | [restored](upstream-repeat/restored.png) | [repeated](upstream-repeat/repeated.png) | [zero_scale](upstream-repeat/zero_scale.png) |

With opt-in, activation changes the image. Returning to base and setting scale to zero both reproduce the initial RGB pixels. Reactivation reproduces the first adapted image. With the flag omitted, the test requires a RuntimeError mentioning `--enable-moe-lora` before it generates the second, pixel-identical base image. The [rejected request](candidate-default/rejection.txt) produces no PNG.

## RGB differences

MAE is the mean absolute difference over all RGB channel values on a 0–255 scale. Max is the largest channel difference. The two separate upstream starts measure run-to-run variability for this fixture. Pixel equality is checked within each launch. Comparisons between launches are descriptive and have no acceptance threshold. These results do not establish throughput, quantized GPU behavior, XPU behavior or a particular kernel selection.

| Pair | MAE | Max | Differing pixels |
|---|---:|---:|---:|
| upstream: baseline/adapted | 2.451383 | 11 | 259530 |
| upstream: baseline/restored | 0.000000 | 0 | 0 |
| upstream: adapted/repeated | 0.000000 | 0 | 0 |
| upstream: baseline/zero_scale | 0.000000 | 0 | 0 |
| candidate: baseline/adapted | 2.590745 | 11 | 260699 |
| candidate: baseline/restored | 0.000000 | 0 | 0 |
| candidate: adapted/repeated | 0.000000 | 0 | 0 |
| candidate: baseline/zero_scale | 0.000000 | 0 | 0 |
| upstream vs candidate opt-in: baseline | 0.354636 | 3 | 164715 |
| upstream vs candidate opt-in: adapted | 0.563756 | 5 | 200781 |
| upstream vs candidate opt-in: restored | 0.354636 | 3 | 164715 |
| upstream vs candidate opt-in: repeated | 0.563756 | 5 | 200781 |
| upstream vs candidate opt-in: zero_scale | 0.354636 | 3 | 164715 |
| upstream initial vs independent upstream repeat: baseline | 0.685273 | 5 | 204846 |
| upstream repeat vs candidate opt-in: baseline | 0.610481 | 4 | 197264 |
| upstream initial vs independent upstream repeat: adapted | 0.688663 | 5 | 217941 |
| upstream repeat vs candidate opt-in: adapted | 0.452717 | 4 | 192536 |
| upstream initial vs independent upstream repeat: restored | 0.685273 | 5 | 204846 |
| upstream repeat vs candidate opt-in: restored | 0.610481 | 4 | 197264 |
| upstream initial vs independent upstream repeat: repeated | 0.688663 | 5 | 217941 |
| upstream repeat vs candidate opt-in: repeated | 0.452717 | 4 | 192536 |
| upstream initial vs independent upstream repeat: zero_scale | 0.685273 | 5 | 204846 |
| upstream repeat vs candidate opt-in: zero_scale | 0.610481 | 4 | 197264 |
| candidate default vs upstream: base image | 0.568130 | 4 | 199463 |
| candidate native before vs after rejected expert adapter | 0.000000 | 0 | 0 |

## Verification and rerun

Run `python verify.py` with Python 3.11+, Pillow and NumPy to recheck the 17 PNG digests, source pins, matching adapter digests, lifecycle equalities and all 25 [comparisons](comparisons.json). Each launch folder has its deploy YAML, environment, adapter description and PNG checksums. The source test matches `--enable-moe-lora` in the exception message. The saved exception line comes from the candidate log.

For an inference rerun, put clean checkouts named `moe-current` (head) and `moe-current-base` (merge base) alongside `repro/`. Prepare the CUDA Python environment at `moe-venv` with the [recorded versions](candidate-opt-in/environment.json) and repository test dependencies. Inside a four-GPU allocation set `HUNYUAN_IMAGE3_MODEL` to the pinned local snapshot and `HF_HOME` to the offline cache, then run `bash repro/run.sh`. This copy parameterizes site paths and uses a generic temporary directory prefix. Set the CUDA library path for your environment. The local build metadata reported vLLM-Omni 0.34.0.dev0 against vLLM 0.35.0. The harness checks source paths and the loaded configuration, binding and manager files against Git and records the test digest. The environment also warned about the optional Mooncake EP extension.

The [CPU checks](checks/) are separate. From each checkout put that checkout on PYTHONPATH and run `python /path/to/repro/gate.py OUTPUT.json` for the configuration table. Counts in [summaries.txt](checks/summaries.txt) overlap.
