# HunyuanImage-3.0 AR + DiT accuracy on L20X

Both image-editing cases for [#11309](https://github.com/vllm-project/vllm-omni/pull/11309) ran at `e6ff809de59b8e6e0017b059320a50cc76290115`. The [upstream test](https://github.com/vllm-project/vllm-omni/blob/e6ff809de59b8e6e0017b059320a50cc76290115/tests/e2e/accuracy/test_hunyuan_image3.py) compares an image and generated text with the checked-in references. Both cases ran sequentially on the same four L20X GPUs. Each used AR TP2 and DiT TP2, eager execution, BF16 without quantization, TORCH_SDPA, seed 42, 1280×720, eight steps and guidance 2.5. The checkpoint was `tencent/HunyuanImage-3.0-Instruct-Distil` at `c8ffd07206f1b843697606968196e8f59f8ff38c`.

| Case | SSIM | PSNR (dB) | CLIP | Text similarity | Matched prefix (characters) | Required tags |
|---|---:|---:|---:|---:|---:|---:|
| Default floor | 0.23 | 12.5 | 90 | 0.90 | 10 | 7/7 |
| [online](image_online.png) | 0.232879 | 12.778736 | 94.924140 | 0.960938 | 21 | [7/7](cot_online.txt) |
| [offline](image_offline.png) | 0.241854 | 13.196770 | 94.024998 | 0.950195 | 21 | [7/7](cot_offline.txt) |

The [full-precision results](results.json) include pytest status, output checksums and marker names. Each result records one passed test with no skips.

The [attempts](attempts.json) include selected JUnit fields, process exit codes and the first import error. The first online launch stopped before inference because the host OpenAI SDK 2.48.0 lacked `openai.types.live`. The retry used the 3.18.0 SDK and its dependencies on PYTHONPATH in the same allocation, matching the minimum in [requirements/common.txt](https://github.com/vllm-project/vllm-omni/blob/e6ff809de59b8e6e0017b059320a50cc76290115/requirements/common.txt#L5). The offline run used the original host SDK. The original setup failure remains in the timeline. The outer shell retained that initial nonzero status. The successful offline case and the online retry each returned zero and passed in their respective JUnit reports. At online shutdown the Python resource tracker warned about one shared memory object. The original run also emitted version and optional extension warnings.

The [timeline](timeline.txt) uses the host time with its UTC offset. [Environment](environment.json) and [source file digests](sources.json) identify the inputs.

L20X used the default reference floors. The hardware decorator lists H100, B200 and A3. These are local L20X results. This check measures agreement with the fixture on one input and seed. It cannot establish exact equality with another commit, isolated AR speedup, or behavior on other accelerators.

## Verify

Use `python verify.py` with Pillow to check digests, dimensions, tags and the recorded floors. Pass the pinned Omni checkout as a positional argument to check the source files and recompute PSNR from the two RGB images and the matching prefix from the two text files. To regenerate the model-based metrics, rerun the pytest cases with the reference assets and scorer models available.

## Reproduce

Use a clean checkout of the pinned head and the recorded environment in a four-GPU allocation. Set `HUNYUAN_MODEL_PATH` to the local checkpoint snapshot and provide the two input URLs from [it2i.jsonl](https://github.com/vllm-project/vllm-omni/blob/e6ff809de59b8e6e0017b059320a50cc76290115/tests/assets/hunyuan_image3/it2i.jsonl) and cached BAAI/bge-m3 and openai/clip-vit-base-patch16. Use the recorded OpenAI SDK per mode to match the run. For a new setup install the repository requirements with `openai>=3.18.0`. The runs used an offline Hugging Face model cache.

```bash
set -e
export PYTHONPATH="$PWD" VLLM_WORKER_MULTIPROC_METHOD=spawn DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export ACC_BENCH_RESULT_DIR="$(mktemp -d)"
testpath=tests/e2e/accuracy/test_hunyuan_image3.py
for mode in online offline; do
  python -m pytest -o addopts="--strict-markers --strict-config" -p no:cacheprovider -sv "$testpath::test_hunyuan_image3_ar_tp2_dit_tp2_it2i_$mode" --run-level full_model --junitxml="$ACC_BENCH_RESULT_DIR/$mode.xml"
done
```
