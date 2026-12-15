# HunyuanImage-3.0 expert adapter lifecycle on L20X

PR 10920 head `c96a3d8899dbe45745487c8f0c8e2cbaaaed69b4` was compared to `da386ddd4ff305a6338dbe070acd82c567bf4268`. Four fresh BF16 processes used TP4 on the same four L20X devices, checkpoint `tencent/HunyuanImage-3.0-Instruct` at `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`, seed 42, 512 by 512, two denoising steps and guidance 1. The exact prompt was “A red ceramic teapot on a wooden table.”

The fixture in `tests/e2e/accuracy/test_hunyuan_image3_moe_lora.py` generated identical rank-8 adapter bytes in three independent runs. The default candidate reused the same bytes for the rejection check. Each successful opt-in sequence contains a base image, adapted image, restoration, reactivation and zero-scale result. The default candidate records a base image, request rejection and restoration. The comparison file reports per-channel RGB differences on the 0–255 scale. This single-prompt test makes no latency or broad image-quality claim.

## Reproduction

Use the packages recorded in each environment file. The generated Omni package label was 0.34.0.dev0 and produced a version warning with vLLM 0.35.0. The harness checks the checkout path and compares the loaded configuration and LoRA manager files with git at each measured SHA. Optional Mooncake EP was unavailable. Only BF16 on L20X was tested on device. CPU config results include online quantization settings and do not demonstrate actual accelerator kernel selection.

Provide clean checkouts named `moe-current` and `moe-current-base` alongside a `moe-venv` Python environment in the directory with `repro`. Set the model and library locations in the script for the host and run `bash repro/run.sh` under a four-device scheduler allocation. The script runs the CUDA QKV cases and four service arms and computes the comparison file. Each arm's public environment file removes the host paths and names the checkpoint revision. The generated adapter binaries are represented by the fixture, configuration and digest. Images are the actual PNGs.

For the CPU config comparison, use each checkout on PYTHONPATH and run `python repro/gate.py OUTPUT.json` from that checkout with vLLM 0.35.0 and PyTorch 2.11.0. The focused node list records the separate CPU pytest selection.

## Additional CPU coverage

The follow-up check uses the real serve parser and production subparser destination, propagates CLI provenance and explicit fields through prepare_stage_config_inputs and VllmOmniConfig, projects the diffusion field, and gives the resulting flag to the actual worker vLLM config builder with a test MoE config. This tests configuration handoff without starting an HTTP server. The manager unit case uses a fake expert runner and dense layer to check target selection only. Run these tests on c96a3d8899db with the evidence directory set as D.

```bash
python3 -m pytest -q -o addopts= --disable-warnings "$D/checks/test_config_cli.py" tests/diffusion/lora/test_lora_manager.py::test_dense_only_adapter_still_wraps_without_moe_token_capacity tests/entrypoints/test_serve.py::test_enable_moe_lora_cli_can_override_stage_opt_in
python3 -m pytest -q -o addopts= --disable-warnings tests/diffusion/diffusion_kv/test_initialization.py -k 'xpu or opts_in_moe_lora'
```

All eight cases in the first selection and all seven in the second passed. These overlap the previous focused tests. The XPU checks use a mocked platform on CPU.
