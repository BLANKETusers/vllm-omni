# HunyuanImage-3.0 shared versus packed rotary

`base.sha` is the merged shared-factor implementation. `candidate.sha` includes the attention dispatch regression. Run from the candidate checkout with both git revisions available.

```bash
python3 -m pytest -q -o addopts= tests/model_executor/models/hunyuan_image3
python3 /path/to/compare.py
```

The comparison reads the rotary class from the exact baseline git object and imports the candidate. It checks 240 CPU combinations of FP32, FP16, BF16, token counts 1, 8, 13, 129 and 2048, one- and three-axis positions, MHA and GQA widths and four factor modes. It checks the Q/K/V byte contents, Q/K contiguity, and V pointer and strides. The Dynamo checks use dynamic shapes, fullgraph and the eager backend. Tests used Python 3.12, vLLM 0.35.0 and PyTorch 2.11.0. These are correctness checks. CPU results carry no claim about accelerator latency.
