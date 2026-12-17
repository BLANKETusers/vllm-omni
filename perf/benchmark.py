"""Benchmark HunyuanImage tiled VAE forward paths in one scheduled CUDA process."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace as NS
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from load_vae import load_vae, snapshot
from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import HunyuanImage3Pipeline
from vllm_omni.diffusion.vae_tile_serving import setup_vae_tile_runners
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _close_vae_tile_runtime

p=argparse.ArgumentParser()
p.add_argument("--size", type=int,default=1024)
p.add_argument("--warm",type=int,default=3)
p.add_argument("--steps",type=int,default=8)
p.add_argument("--rounds",type=int,default=2)
p.add_argument("--out",default="measurements")
p.add_argument("--modes",default="native,auto,autog")
args=p.parse_args()
out=Path(args.out)
out.mkdir(exist_ok=False, parents=True)
device=torch.device("cuda:0")
torch.cuda.set_device(device)
torch.manual_seed(10537)
dtype=HunyuanImage3Pipeline.vae_autocast_dtype
MIB=2**20

def emit(name,x):
    with open(out/name,'a') as f:
        print(json.dumps(x,default=str,allow_nan=False),file=f)
    print(name,json.dumps(x,default=str)[:500],flush=True)

def memory():
    return {"allocated":torch.cuda.memory_allocated()/MIB,"reserved":torch.cuda.memory_reserved()/MIB,
            "peak_allocated":torch.cuda.max_memory_allocated()/MIB,"peak_reserved":torch.cuda.max_memory_reserved()/MIB}

def sync():
    torch.cuda.synchronize(device)

def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def compare(t,r):
    a=t.detach().cpu()
    assert a.shape==r.shape and a.dtype==r.dtype
    d=(a.float()-r.float()).abs()
    assert torch.isfinite(d).all(), "nonfinite difference"
    return {"max_abs":float(d.max()),"mean_abs":float(d.mean()),"rmse":float(d.square().mean().sqrt()),"exact":torch.equal(a,r),
            "sha256":digest(a),"native_sha256":digest(r)}

def read_image(name):
    y,x=np.mgrid[:args.size,:args.size]
    a=np.stack([x%256,y%256,((x//32+y//32)%2)*255] if name=="grid" else [128+100*np.sin(x/29),128+100*np.cos(y/33),128+110*np.sin(np.hypot(x-512,y-512)/9)],axis=-1).astype(np.uint8)
    Image.fromarray(a).save(out/f"{name}.png")
    return (torch.from_numpy(a).permute(2,0,1).float()/127.5-1)[None,:,None].contiguous().to(device)

def save_image(t,name):
    a=((t[0,:,0].float()+1)*127.5).round().clamp(0,255).byte().permute(1,2,0).cpu().numpy()
    Image.fromarray(a).save(out/name)

def encode(vae,x):
    with torch.autocast('cuda',dtype=dtype):
        return vae.encode(x).latent_dist.parameters

def decode(vae,z):
    with torch.autocast('cuda',dtype=dtype):
        return vae.decode(z).sample

def arm(vae,mode,round_idx,pairs,refs):
    graph=mode.endswith("g")
    k=1 if mode=="native" else "auto"
    worker=DiffusionWorker.__new__(DiffusionWorker)
    worker.rank=0
    worker.device=device
    worker.model_runner=NS(pipeline=NS(vae=vae,vae_autocast_dtype=dtype))
    worker.od_config=NS(step_execution=True,vae_use_tiling=True,vae_tile_batch_size=k,vae_tile_graph=graph,
                        additional_config={"diffusion_kv_profile_height":args.size,"diffusion_kv_profile_width":args.size})
    gc.collect()
    torch.cuda.empty_cache()
    sync()
    torch.cuda.reset_peak_memory_stats()
    before=memory()
    t=time.perf_counter()
    rep=setup_vae_tile_runners(worker)
    sync()
    prep=time.perf_counter()-t
    after=memory()
    print("prepare",round_idx,mode,round(prep,3),"seconds","reserved MiB",round(after["reserved"]),flush=True)
    try:
        if mode=="native":
            assert rep is None and not getattr(vae,"vae_tile_runner",None) and not getattr(vae,"vae_tile_encode_runner",None)
        else:
            if not rep or rep.get("failed") or len(rep["prepared"])!=2:
                emit("declined.jsonl",dict(mode=mode,round=round_idx,report=rep))
                return
        def step(i):
            x,z=pairs[i%len(pairs)]
            sync()
            a=time.perf_counter_ns()
            enc=encode(vae,x)
            sync()
            b=time.perf_counter_ns()
            dec=decode(vae,z)
            sync()
            c=time.perf_counter_ns()
            return [(b-a)/1e6,(c-b)/1e6,(c-a)/1e6],enc,dec
        for i in range(args.warm):
            step(i)
        sync()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for i in range(args.steps):
            timing,enc,dec=step(i)
            times.append(timing)
            del enc,dec
        hot=memory()
        retained=[step(i)[1:] for i in range(len(pairs))]
        checks=[{"encode":compare(a,refa),"decode":compare(b,refb)}
                for (a,b),(refa,refb) in zip(retained,refs)]
        if round_idx==1:
            for i,(a,b) in enumerate(retained):
                save_image(b,f"{mode}-{i}-decode.png")
                save_image(decode(vae,a.chunk(2,dim=1)[0].contiguous().to(torch.bfloat16)), f"{mode}-{i}-roundtrip.png")
        stats={}
        for name,attr in (("encode","vae_tile_encode_runner"),("decode","vae_tile_runner")):
            r=getattr(vae,attr,None)
            if r is not None:
                stats[name]=dict(r.last_run)
        med=[round(statistics.median(v),4) for v in zip(*times)]
        emit("observations.jsonl",dict(mode=mode,round=round_idx,p50_ms=med,peak_reserved_mib=hot["peak_reserved"],
              max_abs=[max(x[a]["max_abs"] for x in checks) for a in ("encode","decode")],
              runtime={key:[s["batch_size"],s["mode"],s["units"],s["graph_batches"]] for key,s in stats.items()},
              prepare_s=prep,timing_ms=times,checks=checks,before=before,after_prepare=after,hot=hot,stats=stats))
        (out/f"{round_idx}-{mode}-prepare.json").write_text(json.dumps(rep,default=str,indent=2))
    finally:
        _close_vae_tile_runtime(worker)
        vae.attach_vae_tile_runner(None)
        vae.attach_vae_tile_encoder(None)

@torch.inference_mode()
def main():
    import vllm, diffusers
    emit("environment.jsonl",dict(sha=os.environ["OMNI_SHA"],snapshot=snapshot.name,device=torch.cuda.get_device_name(0),
         total_mib=torch.cuda.get_device_properties(0).total_memory/MIB,torch=torch.__version__,cuda=torch.version.cuda,
         cudnn=torch.backends.cudnn.version(),vllm=vllm.__version__,diffusers=diffusers.__version__,
         weights="bfloat16",image="float32",latent="bfloat16",autocast=str(dtype),args=vars(args)))
    vae=load_vae(device)
    pairs=[]
    refs=[]
    for name in ["grid","waves"]:
        x=read_image(name)
        enc=encode(vae,x)
        z=enc.chunk(2,dim=1)[0].contiguous().to(torch.bfloat16)
        dec=decode(vae,z)
        assert torch.isfinite(enc).all() and torch.isfinite(dec).all()
        pairs.append((x,z))
        refs.append((enc.cpu(),dec.cpu()))
        emit("inputs.jsonl",dict(name=name,pixels=list(x.shape),latent=list(z.shape),image_sha256=digest(x.cpu()),
                                 latent_sha256=digest(z.cpu()),moments_sha256=digest(enc.cpu()),decoded_sha256=digest(dec.cpu())))
        del enc,dec
    modes=args.modes.split(',')
    for r in range(args.rounds):
        for mode in (modes if r%2==0 else modes[::-1]):
            arm(vae,mode,r+1,pairs,refs)
    print("BENCHMARK_COMPLETE",flush=True)

if __name__=="__main__":
    main()
