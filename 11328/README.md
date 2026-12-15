# Hunyuan AR routing checks

Compared `486ea32b732b278f2d1e0784021185932c34f2e3` and `ad5c1cab05209372738b862d1488e9d505b782d3` using vLLM 0.35.0, PyTorch 2.11.0 and CPU Gloo. This is a transport correctness test. No accelerator latency or end-to-end speedup is inferred.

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
