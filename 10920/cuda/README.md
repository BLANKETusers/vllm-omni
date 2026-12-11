# HunyuanImage-3.0 diffusion expert LoRA on four NVIDIA L20X GPUs

All arms used the same local BF16 checkpoint at revision `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`, 512 × 512, seed 42, guidance 1, two denoising steps and TP4. The synthetic PEFT adapter has rank 8, targets all gate/down/up expert projections in layers 0 and 1, and was generated with seed 8182. Its file SHA-256 is `74ec2fa13bdc64b56f69c588fb6c9fd8bd73e0f570a900beff20e8155a00760a`.

| Source and configuration | Same-process outcome |
| --- | --- |
| Upstream `4fcbae0d`, default | Applying the adapter changed the image. Removal and zero scale restored the base image exactly, and reactivation reproduced the adapted image exactly. The independent upstream repeat passed the same checks. |
| Candidate `e652744c`, `enable_moe_lora: true` on the diffusion stage | The adapter changed RGB pixels by mean 2.50001 on the 0–255 scale, maximum 10. Removal and zero scale restored the base image exactly, and reactivation reproduced the adapted image exactly. |
| Candidate `e652744c`, default | Base inference succeeded. The same expert request was rejected with the startup opt-in instruction. Subsequent base inference on that instance produced an identical image. |

Across fresh processes the candidate opt-in and first upstream runs differed by RGB MAE 0.46337 for the base image and 0.50779 for the adapted image. Two fresh upstream runs also differed, by 0.39174 and 1.05112 respectively. These are observed single-seed comparisons. The same-process restoration and reactivation checks above are pixel-exact. The L20X experiment used BF16. Earlier GB200 NVFP4/FP8 validation is recorded separately at its original commit in the PR.

Each arm directory contains its deployed configuration, environment, image checksums, generated PNGs and allowlisted worker events. `comparisons.json` contains pixel-level comparisons. `cuda-tests.json` records the three QKV adapter CUDA regressions. `timing.json` records each arm's boundary and available timestamps. To reproduce, invoke `repro/arm.py` from each pinned source checkout with that checkout on `PYTHONPATH` and the local model snapshot in `HUNYUAN_IMAGE3_MODEL`. In an empty output parent, run `candidate-opt-in`, `upstream-default`, `candidate-default` and `upstream-repeat`, passing each arm name and its new output directory. Run `repro/compare.py OUTPUT_PARENT` afterwards. The native-default rejection arm reads the adapter and deployment from the sibling `candidate-opt-in` directory.
