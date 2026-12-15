from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding
from vllm_omni.model_executor.models.hunyuan_image3._hunyuan_v1_vendored import HunYuanAttention

root=Path(__file__).resolve().parent
arm=sys.argv[1]
sha=subprocess.check_output(["git","rev-parse","HEAD" if arm=="candidate" else "6b1b94eb996e"],text=True).strip()
import vllm_omni
for name in ("hunyuan_image3", "_hunyuan_v1_vendored"):
    rel="vllm_omni/model_executor/models/hunyuan_image3/"+name+".py"
    assert (Path(vllm_omni.__file__).resolve().parent.parent/rel).read_bytes()==subprocess.check_output(['git','show',sha+':'+rel])
assert sha==(root/(arm+".sha")).read_text().strip()

class CounterMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls=Counter()
        self.trig=Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.calls[str(func)]+=1
        if func in (torch.ops.aten.sin.default,torch.ops.aten.cos.default):
            self.trig[str(func)]+=args[0].numel()
        return func(*args,**(kwargs or {}))

def run(n):
    torch.manual_seed(11309)
    rope=HunyuanImage3RotaryEmbedding(128)
    positions=torch.arange(n)
    qkv=torch.randn(n,1536).to(torch.bfloat16)
    block=SimpleNamespace(qkv_proj=lambda h:(h,None),q_size=1024,kv_size=256,rotary_emb=rope,
                          use_qk_norm=False,attn=lambda q,k,v:q,o_proj=lambda x:(x,None))
    calls=CounterMode()
    outputs=[]
    with torch.no_grad(), calls:
        factors=rope.prepare_factors(positions,qkv.dtype) if arm=='candidate' else rope.cos_sin(positions)
        for i in range(32):
            q,(k,v)=HunYuanAttention.forward(block,factors,qkv)
            outputs.append((q,k,v))
    digest=hashlib.sha256()
    for tensors in outputs:
        for x in tensors:
            digest.update(x.contiguous().view(torch.uint8).numpy().tobytes())
    return dict(tokens=n,sha=sha,observed_calls=dict(calls.calls),trig_elements=dict(calls.trig),output_hash=digest.hexdigest())

rows=[run(n) for n in (8,128)]
(root/(arm+"-counts.json")).write_text(json.dumps(rows,indent=2)+"\n")
for r in rows:
    print(arm,r['tokens'],r['output_hash'][:12],r['trig_elements'],{k:v for k,v in r['observed_calls'].items() if k in ['aten._to_copy.default','aten.mul.Tensor','aten.add.Tensor','aten.cat.default','aten.clone.default']})
