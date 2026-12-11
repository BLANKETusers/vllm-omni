import hashlib
import json
import sys

import torch
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding

def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

rows={}
for length in (1,7,129):
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for heads, kv_heads in [(1,1),(8,2),(12,1)]:
            generator=torch.Generator().manual_seed(997)
            x=torch.randn(length, (heads+2*kv_heads)*128,generator=generator).to(dtype)
            q,k,v=x.split([heads*128,kv_heads*128,kv_heads*128],dim=-1)
            rope=HunyuanImage3RotaryEmbedding(128)
            for image_positions in (False,True):
                p=torch.arange(length)*8
                if image_positions:
                    p=torch.stack([p-10,p*13+104,p//3-19])
                for mixed in (False,True):
                    if hasattr(rope,'apply_packed'):
                        prep=rope.prepare_factors(p, torch.float16 if mixed and dtype!=torch.float16 else torch.bfloat16 if mixed else dtype)
                        out_q,out_k,out_v=rope.apply_packed(prep,x,heads*128,kv_heads*128)
                        assert v.data_ptr()==out_v.data_ptr() and v.stride()==out_v.stride()
                    else:
                        prep=rope.cos_sin(p) if hasattr(rope,"cos_sin") else p
                        out_q,out_k=rope(prep,q,k)
                    rows[str((length,dtype,heads,kv_heads,image_positions,mixed))]=[fingerprint(a) for a in (out_q,out_k)]
open(sys.argv[1],"w").write(json.dumps(rows,sort_keys=True))
