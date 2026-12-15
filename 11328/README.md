# Hunyuan AR routing checks

Compared `486ea32b732b278f2d1e0784021185932c34f2e3` and `f7765338189d54fd292837e5a9fd1d61a67464d0` using vLLM 0.35.0, PyTorch 2.11.0 and CPU Gloo. This is a transport correctness test. No accelerator latency or end-to-end speedup is inferred.

For both checkouts the harness uses the real `HunyuanImage3SparseMoeBlock.forward`, the compact routing representation, upstream `MoERunner._maybe_dispatch` and `CustomRoutingRouter.select_experts`. The deterministic gate and expert wrapper supply synthetic activations and capture the inputs and outputs. CPU groups emulate the configured parallel topology with two real Gloo ranks. The harness explicitly selects compact mode. The in-repo integration test checks branch selection during block construction and direct FP32 handoff in TP-only mode.

Both arms agree for every expert ID, weight byte and routing payload size in all 12 cases on both ranks, including tied and close logits. Top-8 with eight rows transports 512 bytes of routing data. Other tensors and protocol overhead are excluded.

Run the first command in the baseline checkout and the next two in the candidate checkout. Set D to this directory and use the same Python environment for each invocation.

```bash
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1
PYTHONPATH="$PWD:$PYTHONPATH" python3 -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 "$D/gloo_router.py" base "$D"
PYTHONPATH="$PWD:$PYTHONPATH" python3 -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 "$D/gloo_router.py" candidate "$D"
PYTHONPATH="$PWD:$PYTHONPATH" python3 "$D/router_exact_check.py" cpu
python3 "$D/compare_ranks.py"
```

The direct callback sweep uses 108 cases and 62,010 token rows. It compares against the former softmax, top-k, normalization, cast and packing order.

For the final head, run `python3 -m pytest -q -o addopts= tests/model_executor/models/hunyuan_image3 -m 'core_model and cpu and not omni'`. All 21 tests passed. The real factory case creates a vLLM configuration and a one-rank Gloo group, builds the model block, and calls the actual router installed on the resulting expert module. The tests exercise dispatch and routing without invoking a fused accelerator MLP. The two-rank comparison reuses the same baseline records and remeasures the candidate after removing an extra index cast in compact mode.
