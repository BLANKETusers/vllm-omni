# Ulysses CE overlap workspace pressure probe for vllm-project/vllm-omni#12082

This controlled component test intentionally fills most of the free memory on two exclusively allocated peer-accessible GPUs. Run it only on dedicated devices after selecting them with your GPU scheduler. It uses a large uninitialized allocation and a 2048 MiB freed cache block per device. It does not load a model. Adapt the free-space margin for allocators other than the standard PyTorch caching allocator.

Run the following from each vLLM-Omni checkout. Use ARM=base for 6ca06f24 and ARM=ulysses for 5a0050d7. Keep the probe outside the checkout.

```bash
PYTHONPATH="$PWD:$PYTHONPATH" ARM=base python -m torch.distributed.run --standalone --nproc-per-node=2 /path/to/pressure.py
```

The base and ulysses text files list the corresponding commit and rank-level log excerpts. The bit-exact check is the unchanged two-GPU test in `tests/diffusion/distributed/test_ulysses_ce_overlap.py` on the fixed branch.

2× NVIDIA L20X, PyTorch 2.14.0+cu130, vLLM 0.35.0. Experiment and write-up assisted by Codex.
