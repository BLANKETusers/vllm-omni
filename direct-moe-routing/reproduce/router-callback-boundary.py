"""Verify the production model forward reaches the upstream router boundary on CPU."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm_omni.model_executor.models.hunyuan_image3 import hunyuan_image3

def check(dtype, k):
    data=torch.randn(2,3,16, dtype=dtype, generator=torch.Generator().manual_seed(44))
    logits=torch.randn(6,128, generator=torch.Generator().manual_seed(101))[:,::2]
    logits[0].zero_()
    logits[1,:9]=torch.linspace(10.,10.001,9)
    fn=getattr(hunyuan_image3,"_hunyuan_image3_topk",None)
    is_direct=fn is not None
    if not is_direct:
        fn=hunyuan_image3._hunyuan_image3_unpack_packed_topk
    receipt={}
    def gate(x):
        assert torch.equal(x,data.reshape(6,16).float()) and x.dtype==torch.float32
        return logits, None
    def callback(**kw):
        value=kw['gating_output'];activ=kw['hidden_states']
        assert value.shape==(6,64 if is_direct else 2*k) and value.dtype==torch.float32
        assert activ.dtype==dtype and kw['topk']==k and kw['renormalize'] is False
        if is_direct: assert value.data_ptr()==logits.data_ptr()
        receipt.update(input_shape=list(value.shape), activation_dtype=str(activ.dtype), input_dtype=str(value.dtype), same_logit_storage=value.data_ptr()==logits.data_ptr())
        return fn(**kw)
    router=CustomRoutingRouter(top_k=k,global_num_experts=64,custom_routing_function=callback,renormalize=False)
    def experts(*,hidden_states,router_logits):
        weights,ids=router.select_experts(hidden_states=hidden_states,router_logits=router_logits)
        v,i=torch.topk(torch.softmax(logits,dim=-1,dtype=torch.float32),k,dim=-1)
        ref=(v/v.sum(-1,keepdim=True).clamp(min=1e-8)).to(dtype).float()
        assert weights.is_contiguous() and ids.is_contiguous()
        assert weights.dtype==torch.float32 and ids.dtype==torch.int32
        assert torch.equal(ref.view(torch.uint8),weights.view(torch.uint8))
        assert torch.equal(i.int(),ids)
        receipt.update(weight_bytes_exact=True,expert_ids_exact=True)
        return hidden_states
    wrapped=SimpleNamespace(top_k=k,gate=gate,experts=experts)
    returned=hunyuan_image3.HunyuanImage3SparseMoeBlock.forward(wrapped,data)
    assert returned.shape==data.shape and torch.equal(returned,data)
    return receipt
rows=[check(d,k) for d in (torch.float16,torch.bfloat16,torch.float32) for k in (1,8)]
Path(sys.argv[1]).write_text(json.dumps(rows,indent=2)+'\n')
