# HunyuanImage-3.0-Instruct-Distil VAE validation for RFC 10537

On one NVIDIA L20X per run. Python 3.12, vLLM 0.35.0, torch 2.14.0+cu130, CUDA 13.0. Model snapshot c8ffd07206f1b843697606968196e8f59f8ff38c. The combined stack is ada8ea58f0bf7a4c7858fec149183b7f8e22082c, targeting 30fd6e654bf4f0e3348c937ce5a3302e1988afd5 on main. Set CKPT to the local snapshot path and OMNI_SHA to the candidate revision. Use a fresh output directory on reruns.

## VAE microbenchmark

On the candidate checkout, use PYTHONPATH pointing at that checkout and run python perf/benchmark.py --out repeat --modes native,auto,autog from here. Native uses tiled execution without a runner. Auto selects per-shape K. Autog also enables capture. Three warmups per mode then eight synchronized observations per round, two rounds in reverse order. Inputs are procedural grid and wave images. Decode uses a fixed posterior mean from native encode. Roundtrip images include candidate encode differences. No diffusion sampling is involved here.

The primary perf/step records have step_execution=True for BF16 latent preparation. The preliminary perf/results records used the same script with step_execution=True omitted. That prepared a float32 decode example, so BF16 decode missed the signature and ran eagerly. Those diagnostic timing records are excluded from the primary summary.

## HTTP pipeline

Set ROOT to the absolute e2e directory. Provide the baseline main checkout as bugbefore and the candidate as repo next to e2e. Run from repo with PYTHONPATH set to the candidate, using python "$ROOT/servebench.py" --name repeat --arms native,autog --quant fp8 --passes 1 --samples 3 --warm 1. The launcher selects the corresponding checkout for each subprocess. The manifest commit identifies the candidate. Both use native tiling geometry, TP1, one VAE rank and the same server flags except tile batching and graph. See the two stage YAMLs, request code and raw records. Graph is enabled only for VAE in the candidate. The server reports stage durations and peak memory. HTTP timings exclude startup. All edits use the identical conditioning PNG from the baseline warmup.

Run python summarize.py here to verify hashes and reproduce the paired pixel and latency checks. The three measured seeds per task are a smoke comparison. This sample does not establish general quality parity or a population-level speedup.
