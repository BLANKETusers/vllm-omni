# Generated samples for vllm-project/vllm-omni#11959

These are raw AI-generated MP4 responses, for a seed regression check only. Each contains 25 frames at 8 fps, 384×256, 3.125 s. The same request asked for 9 frames on both revisions. No visual-quality claim.

| Request | Before (6ca06f24) | After (5cb32d90) |
|---|---|---|
| Omitted seed, 1 | [video](before/1.mp4) | [video](after/1.mp4) |
| Omitted seed, 2 | [video](before/2.mp4) | [video](after/2.mp4) |
| Omitted seed, 3 | [video](before/3.mp4) | [video](after/3.mp4) |
| Seed 0, 1 | [video](before/4.mp4) | [video](after/4.mp4) |
| Seed 0, 2 | [video](before/5.mp4) | [video](after/5.mp4) |

Each results.txt records the checkout, responses, decoded RGB24 SHA-256 hashes and serving-layer seed values before the diffusion fallback.

- Checkpoint `bytedance-research/Lance` at `808ffe5019115ca8b621cb7a8fcb216529d2a0fc`, subdirectory `Lance_3B_Video`. Deployment `vllm_omni/deploy/lance.yaml` at each revision.
- Prompt `a cute cat walking in the park, cinematic`. Five sequential POST requests to `/v1/videos/sync`. Set width=384, height=256, fps=8, num_frames=9, num_inference_steps=5 and extra_params={"cfg_text_scale":4.0,"timestep_shift":3.5}.
- Single NVIDIA L20X, torch 2.14.0+cu130, vLLM 0.35.0, diffusers 0.42.1, transformers 5.22.0. Experiment and write-up assisted by Codex.
