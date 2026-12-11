"""Compare Dynamo's full-graph CPU capture with eager execution on the selected checkout."""
import json
import sys
from pathlib import Path

import torch
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding

arm, target = sys.argv[1:]
rope = HunyuanImage3RotaryEmbedding(64)
def rotate(positions, qkv):
    q, k, v = qkv.split((512, 128, 128), dim=-1)
    if arm == "stock":
        a, b = rope(positions, q, k)
    elif arm == "shared":
        a, b = rope(rope.cos_sin(positions), q, k)
    else:
        return rope.apply_packed(rope.prepare_factors(positions, qkv.dtype), qkv, 512, 128)
    return a, b, v

compiled = torch.compile(rotate, fullgraph=True, dynamic=True, backend="eager")
gen = torch.Generator().manual_seed(42)
out = {}
for tokens in (1, 13):
    for three_axis in (False,True):
        pos = torch.arange(tokens)
        if three_axis:
            pos = torch.stack((pos, pos+2, pos*3))
        qkv = torch.randn(tokens,768, generator=gen).to(torch.bfloat16)
        actual = compiled(pos, qkv)
        reference = rotate(pos,qkv)
        out[f"{tokens}_{three_axis}"] = all(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)) for a,b in zip(actual,reference))
assert all(out.values())
Path(target).write_text(json.dumps(dict(arm=arm,backend="eager",fullgraph=True,dynamic=True,bitwise_vs_eager=out),indent=2)+"\n")
