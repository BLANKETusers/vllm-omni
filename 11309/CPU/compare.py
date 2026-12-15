import ast, typing, itertools, torch, subprocess, sys
from typing import NamedTuple,TypeAlias
from torch import nn
def load_class(sha):
    path='vllm_omni/model_executor/models/hunyuan_image3/hunyuan_image3.py'
    text=subprocess.check_output(['git','show',sha+':'+path],text=True)
    names={'HunyuanImage3RotaryEmbedding','PreparedRotaryFactors','RotaryInput'}
    tree=ast.parse(text)
    tree.body=[n for n in tree.body if getattr(n,'name','') in names or isinstance(n,ast.AnnAssign) and getattr(n.target,'id','') in names]
    g=dict(globals())
    exec(compile(tree,sha,'exec'),g)
    return g['HunyuanImage3RotaryEmbedding']
orig=load_class('6b1b94eb996eac774b117a457399ded1637be0fa')
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding as cand
torch.manual_seed(11309)
torch.set_num_threads(2)
cnt=0
def exact(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.view(torch.uint8),b.view(torch.uint8))
for dtype,n,grid,mode,gqa in itertools.product([torch.float32,torch.float16,torch.bfloat16],[1,8,13,129,2048],[0,1],['raw','tuple','prepared','mixed'],[False,True]):
    d=128; qw=8*d; kw=(2 if gqa else 8)*d
    pos=torch.arange(n)
    if grid:pos=torch.stack((pos,pos*2-5,pos//3+9))
    x=torch.randn((n,qw+2*kw),dtype=torch.float32).to(dtype)
    q,k,v=x.split([qw,kw,kw],dim=-1)
    b,c=orig(d),cand(d)
    refq,refk=b(pos,q,k)
    f=pos if mode=='raw' else b.cos_sin(pos) if mode=='tuple' else c.prepare_factors(pos,dtype if mode=='prepared' else torch.bfloat16 if dtype==torch.float16 else torch.float16)
    rq,rk,rv=c.apply_packed(f,x,qw,kw)
    pq,pk=c(f,q,k)
    assert exact(refq,rq) and exact(refk,rk) and exact(refq,pq) and exact(refk,pk) and exact(v,rv),(dtype,n,grid,mode,gqa)
    assert rq.is_contiguous() and rk.is_contiguous()
    assert rv.stride()==v.stride() and rv.data_ptr()==v.data_ptr()
    cnt+=1
print('CPU upstream RoPE class vs imported candidate',cnt,'checks passed for packed and plain Q/K bytes, V bytes and aliasing',flush=True)
def packed(pos,x):
    return c.apply_packed(c.prepare_factors(pos,x.dtype),x,1024,256)
cg=torch.compile(packed,backend='eager',fullgraph=True,dynamic=True)
for n,grid in itertools.product([1,17],[0,1]):
    x=torch.randn(n,1536).to(torch.bfloat16)
    pos=torch.arange(n)
    if grid:pos=torch.stack((pos,pos*2-5,pos//3+9))
    assert all(exact(i,j) for i,j in zip(cg(pos,x),packed(pos,x)))
print('4/4 Dynamo CPU eager fullgraph smoke passed')
