# HunyuanImage-3.0 AR on four Ascend A2 devices

Omni revision `6d47eb1d3e69642a82a94b570d7b4b03bdf76271`, HunyuanImage-3.0-Instruct snapshot `2ec2c78`. Warm median output throughput increased from 35.16 to 100.99 tokens/s (+187.25%). The three paired changes were +210.08%, +173.93% and +182.41%. This compares the whole opt-in profile with a matched eager control. Compilation, fusion settings and graph replay change together. It does not test A3 performance CI or image generation.

## Measurement

A uses the TP4 eager control in `stock.yaml`. The default NPU deployment is TP8. B loads the checked-in `vllm_omni/deploy/hunyuan_image3_ar_a2_graph.yaml` directly. The copy named `graph.yaml` is identical. Each inherits `hunyuan_image3_ar.yaml`. Both arms disable image and img2img, use BF16, TP4, eight sequences, a 4096-token context, up to 2048 scheduled tokens, memory utilization 0.90 and no prefix caching. The startup fields, log excerpts and local log digests are in `engine.json`.

Fresh engines ran A1, B1, an instrumented B diagnostic, B2, A2, A3, B3 in one four-device allocation. See `timeline.txt`. Only the diagnostic used the replay hook. Timing covers admission, prefill, generation and output return. Model initialization, graph capture and the final held-out request are outside this window.

`stage_fixed_with_text.py` contains the prompts. Each timed arm runs two warmups and three batches of eight fixed prompts, with 32 greedy output tokens each, seed 42 and EOS ignored. Each sample is 256 generated tokens divided by wall seconds. The arm throughput is its median of three samples. The headline gain divides the two medians across three pairs. `summary.json` also gives the median of paired ratios separately and the original qualification rule.

Every batch maps the SHA-256 of each ordered input token list to the generated IDs. A1's first batch and held-out request are the references. The 30 batches and six held-out requests cover 246 sequences including repeats and nine distinct prompts. The returned texts in `*.responses.json` cover the last batch and held-out request of each run. Token digests in `verification.json` use compact JSON with sorted keys. Token equality on this fixture does not measure semantic quality or image fidelity.

The diagnostic enables counting after engine startup via a marker. Each .tsv row records the device, request count and token count after a FULL manager call. Each .driver row records one completed call to torch_npu's NPUGraph.replay(). The 62 calls per worker included 31, 1, 1 and 29 manager descriptors at sizes 1, 2, 4 and 8. Across four workers that gives 248 rank-local calls. The two counters observe the same work. Their counts should not be added. Diagnostic throughput is excluded.

## Reproduction

Use Python 3.12 to run `python verify.py` in this folder. This recomputes summary.json and verification.json from the published samples, responses and counters. To repeat the benchmark use a matching Ascend runtime, CANN 9.3.0 batch-invariant custom OPP, four reserved A2 devices and the model cache available offline. Set OMNI_REPO, CHECKPOINT and OUT to absolute paths. Run `bash reproduce.sh` with the allocation's ASCEND_RT_VISIBLE_DEVICES. The portable launcher substitutes local paths for the original host layout. Event distributions may vary between fresh runs.

The vLLM engine reported 0.35.0. Python was 3.12.13, PyTorch 2.13.0+cpu with torch_npu 2.13.0.post1, vllm-ascend label 0.30.0.post2.dev232+ge1ee54b6c. The runtime used packages extracted from vllm-ascend:v0.35.0. An editable installation supplied a generated Omni _version label of 0.34.0rc2.dev334+g129da3620.npu, triggering a compatibility warning. The job prepended the clean checkout to PYTHONPATH and checked its HEAD. A separate `verify_sources.py` check verified module resolution and file content for eight Python files and two YAMLs against Git. This script assumes the original runtime directory layout. The vllm field in source_check.json is empty because the version file had no matching assignment. The startup version is in engine.json.
