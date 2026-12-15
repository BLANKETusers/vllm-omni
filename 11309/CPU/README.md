# HunyuanImage-3.0 shared versus packed rotary

`base.sha` is the merged shared-factor implementation. `candidate.sha` includes the attention dispatch regression. Run from the candidate checkout with both git revisions available.

```bash
python3 -m pytest -q -o addopts= tests/model_executor/models/hunyuan_image3
python3 /path/to/compare.py
```

The comparison reads the rotary class from the exact baseline git object and imports the candidate. It checks 240 CPU combinations of FP32, FP16, BF16, token counts 1, 8, 13, 129 and 2048, one- and three-axis positions, MHA and GQA widths and four factor modes. It checks the Q/K/V byte contents, Q/K contiguity, and V pointer and strides. The Dynamo checks use dynamic shapes, fullgraph and the eager backend. Tests used Python 3.12, vLLM 0.35.0 and PyTorch 2.11.0. These are correctness checks. CPU results carry no claim about accelerator latency.

## Attention dispatch at the two pinned source revisions

The separate script `count_rotary.py` records ATen dispatches on CPU, with identical BF16 projected QKV in a 32-layer loop. It computes shared factors once and calls the vendored `HunYuanAttention.forward` for each layer. The linear projections and attention core are identity fixtures. It hashes every Q/K/V result and verifies the two measured Python modules against the git objects. Use the candidate checkout as working directory with the indicated source directory first on PYTHONPATH.

```bash
PYTHONPATH="$BASE:$PYTHONPATH" python3 "$D/count_rotary.py" base
PYTHONPATH="$CANDIDATE:$PYTHONPATH" python3 "$D/count_rotary.py" candidate
```

At both 8 and 128 tokens, the activation conversion count fell from 66 to 4 for aten._to_copy, multiply calls fell from 130 to 66, additions fell from 64 to 32 and cat calls fell from 65 to 35. The per-function sin and cos element counts halved. The packed path additionally recorded 64 clone calls as it made two contiguous output tensors per layer. The CPU dispatch counts are neither accelerator kernel counts nor latency measurements. Full output digests matched within each shape.
