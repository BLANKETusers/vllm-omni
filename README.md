# Qwen-Image-Layered multi-output decode check

The input is a synthetic drawing. All output PNGs are model-generated diagnostic samples from two denoising steps. This test checks decoding, response count, dimensions and mode. It does not evaluate decomposition quality. Output filenames reflect the expected output-major order of the flat response. The CPU test checks actual grouping with distinguishable layer values.

- [Request data and returned image paths](results.json) and [input](input.png)
- [Baseline n=1](base-n1) and baseline n=2 HTTP 500 in results.json
- [Candidate n=1](fix-n1), [n=2](fix-n2), [n=3](fix-n3)
- Base 1c0a2708e9bf6bc799b9c22d365d7035acaa8f44 and candidate 384154da3a1cca5f107dfb782264552d7530c719
- Checkpoint Qwen/Qwen-Image-Layered at 8f0ca708dfff6ba1dd5f2d85d78f8c108a040bcf, L20X, driver 570.133.20, Python 3.12, vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Diffusers 0.42.1. Both servers used the local checkpoint directory and a loopback port. The commands below use the public model ID and an example port.
- With n=1 the maximum absolute RGBA byte differences per layer between the two runs were [0, 0, 0].

From each code checkout with the checkpoint available, start the server and run request.py from a separate terminal.

    PYTHONPATH=$PWD python -m vllm_omni.entrypoints.cli.main serve Qwen/Qwen-Image-Layered --omni --host 127.0.0.1 --port 8090 --num-gpus 1 --enforce-eager
    python request.py

Codex assisted with the test harness and evidence summary.
