# HunyuanImage-3.0-Instruct serving on four L20X devices

Upstream `4fcbae0d9e6fc2e1383c0540ed711b48dcee694b` and PR 11860 `cf70089a87dd00dcab2b7c2db2bafee8a278c62b` used BF16 checkpoint revision `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`. Every arm started a new four-GPU TP4/EP diffusion service. P is the VAE patch-parallel group size. The timed dataset has three fixed prompt/seed pairs run twice at 1024 × 1024, eight denoising steps, concurrency 1, after one full warmup. All 36 timed requests succeeded. The official benchmark supplies end-to-end latency and throughput. The VAE figure is the server-reported mean duration of HunyuanImage3Pipeline.vae.decode. Time values are seconds.

| P | Mode | Mean E2E | p99 E2E | Requests/s | VAE mean | Sampled worker peaks, rank 0 / 1 / 2 / 3 (MiB) |
|---:|---|---:|---:|---:|---:|---|
| 1 | native | 2.5774 | 2.6381 | 0.3879 | 0.6293 | 48892 / 48872 / 48872 / 48872 |
| 1 | K4 | 2.5180 | 2.6015 | 0.3971 | 0.5670 | 55696 / 55676 / 55676 / 55676 |
| 1 | K4Graph | 2.5152 | 2.6033 | 0.3975 | 0.5585 | 71622 / 71602 / 71602 / 71602 |
| 4 | native | 2.1657 | 2.2477 | 0.4617 | 0.2374 | 50474 / 49560 / 49560 / 49560 |
| 4 | K4 | 2.1801 | 2.2385 | 0.4586 | 0.2243 | 54870 / 51854 / 51854 / 51854 |
| 4 | K4Graph | 2.1743 | 2.2522 | 0.4599 | 0.2268 | 59180 / 55502 / 55502 / 55502 |

Worker peaks are the maximum observed owned GPU-process bytes across each rank during its six timed request windows. NVML samples each 250 ms, so short-lived peaks can exceed these values. The per-arm files also contain device-wide samples and the benchmark’s peak-memory field. Each p99 is the benchmark estimate from six observations.

| P | Candidate vs native | Exact RGB images / 6 | RGB MAE range (0–255) | Largest absolute channel delta |
|---:|---|---:|---:|---:|
| 1 | K4 | 0/6 | 0.239234–0.252684 | 4 |
| 1 | K4Graph | 0/6 | 0.239194–0.252679 | 4 |
| 4 | K4 | 0/6 | 0.122376–0.155992 | 4 |
| 4 | K4Graph | 0/6 | 0.122376–0.155992 | 4 |

The comparisons match prompt, seed and request index within each P. Each same-instance repeated prompt/seed is checked in repeatability.json. Across-arm values include process restart effects as well as runner differences. Each arm directory includes the commands, deployed YAML, per-request latency and stage durations, the six returned PNGs, SHA-256 hashes, and rank-memory measurements.

CUDA Graph preparation records show the admission decisions. The separate post-timing diagnostic directories record the observed service-side graph launches attributable to VAE submit when available. Component-level graph replay evidence is recorded separately.
- P=1 observed 0 graph launches inside VAE submit and 0 graph launches across the available traces.
- P=4 observed 0 graph launches inside VAE submit and 0 graph launches across the available traces.

## Actual replay and output checks

P1-K4Graph entered CudaVaeTileBackend.submit 24 times across the four ranks. The out-of-band profile recorded its direct _decode_tensor callback in 24 of those submissions. There were 0 native graph launches inside submit. The backend source calls this decoder callback on its eager fallback path. The four trace checksums and the matched per-thread spans are in its fallback-evidence.json.
P4-K4Graph entered CudaVaeTileBackend.submit 11 times across the four ranks. The out-of-band profile recorded its direct _decode_tensor callback in 11 of those submissions. There were 0 native graph launches inside submit. The backend source calls this decoder callback on its eager fallback path. The four trace checksums and the matched per-thread spans are in its fallback-evidence.json.

Both workload instances ran with Graph enabled and had captured replicas at admission. These measured profiles exercised eager dispatch for the requested input. The component tests have separate, positive evidence for graph replay. [Numerical context](numerics.md) discusses the differing native and runner autocast policies. [Runtime details](runtime-note.md) and the [shared-cache pilot](pilot-note.md) identify the environment and discarded pilot.
