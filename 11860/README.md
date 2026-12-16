# HunyuanImage-3 HTTP comparison for vllm-project/vllm-omni#11860

These files record the [December 15 build](https://github.com/BLANKETusers/vllm-omni/commit/edb4ce10467dfb768b0624b3fcec8770c1651ca0). Later worker and admission changes have separate CPU tests. This experiment covers one L20X running the standalone HunyuanImage-3 DiT service at concurrency 1. It excludes the AR stage, client decoding and disk writes.

## Matched outputs

[Conditioning PNG for every edit](conditioning.png). Each column below uses seed 42, index 0, first timed pass. These are original PNG bytes. The other timed requests have hashes and comparison records.

| Arm | Generation | Editing |
| --- | --- | --- |
| native | [PNG](native/test-1-0-generate.png) | [PNG](native/test-1-0-edit.png) |
| k4g | [PNG](k4g/test-1-0-generate.png) | [PNG](k4g/test-1-0-edit.png) |
| k1g | [PNG](k1g/test-1-0-generate.png) | [PNG](k1g/test-1-0-edit.png) |
| native2 | [PNG](native2/test-1-0-generate.png) | [PNG](native2/test-1-0-edit.png) |

## Recompute the comparison

- [All 80 timed requests](records/latency.csv) include client latency in ms, peak reserved memory in MiB and SHA-256 digests. [Quality comparisons](records/output_diff.csv) match each candidate to the first native run. [Tile batches](records/tile_runs.csv) report actual replay. [Summary](records/compare.csv) gives pooled latency and peak memory.
- Each arm directory contains stage.yaml and raw.jsonl with the prompts, seeds, raw metrics and four warmups followed by 20 measured requests. Native uses tiling with the runner disabled. k4g and k1g enable graph replay with the indicated tile batch limit. Processes restarted in table order. Within each process the second pass reversed the order.
- Filter out warmups, group by request kind and pool both native runs (20 values). For each candidate (10 values), compute 100 × (1 − candidate median / pooled native median). Use maximum peak_mib / 1024 for peak GiB. Timing spans an HTTP POST to receipt of a complete base64 response.

| Arm | Generation P50 (ms) | Editing P50 (ms) | Peak GiB |
| --- | ---: | ---: | ---: |
| Native pooled | 2107.8 | 2915.4 | 85.8 |
| K=4 graph | 2032.8 | 2814.9 | 118.1 |
| K=1 graph | 2042.7 | 2814.2 | 104.9 |

## Reproduction

HunyuanImage-3.0-Instruct-Distil snapshot c8ffd07206f1b843697606968196e8f59f8ff38c, FP8 with FP16 VAE autocast, PyTorch 2.14.0+cu130, vLLM 0.35.0, Diffusers 0.42.0. Images are 1024 × 1024 with 8 steps, guidance scale 2.5 and seeds 42–46. TP and VAE parallelism are both 1, DiT runs eager with profiling on.

With an allocated single GPU and matching software, set OMNI_REPO to a clean checkout of the pinned revision and CKPT to the snapshot directory. In this directory run `bash run.sh --name repeat --quant fp8`. The harness makes a temporary source copy with logging from observation2.patch. The original run manifest is in [manifest.json](manifest.json).
