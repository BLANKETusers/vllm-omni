"""Load just the Hunyuan image VAE from a pinned local checkpoint."""
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace
from safetensors import safe_open
import torch
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import DistributedAutoencoderKLHunyuan

snapshot=Path(os.environ['CKPT'])
class ImageVAE(DistributedAutoencoderKLHunyuan):
    def init_distributed(self):
        self.distributed_executor=SimpleNamespace(parallel_size=1, parallel_mode="tile")

def load_vae(device):
    cfg=json.loads((snapshot/'config.json').read_text())['vae']
    names=json.loads((snapshot/'model.safetensors.index.json').read_text())['weight_map']
    files=sorted(set(v for k,v in names.items() if k.startswith("vae.")))
    with torch.device("meta"):
        vae=ImageVAE.from_config(cfg)
    state={}
    dtypes=Counter()
    for file in files:
        with safe_open(snapshot/file,framework="pt",device="cpu") as sf:
            for key in sf.keys():
                if key.startswith("vae."):
                    t=sf.get_tensor(key)
                    dtypes[str(t.dtype)]+=1
                    state[key[4:]]=t.to(device=device,dtype=torch.bfloat16)
    vae.load_state_dict(state,strict=True,assign=True)
    vae=vae.eval().requires_grad_(False)
    vae.use_spatial_tiling=True
    print('strict checkpoint load',len(state),sum(x.numel() for x in state.values()),dtypes,'->',vae.dtype,flush=True)
    print('state',Counter(str(p.device) for p in list(vae.parameters())+list(vae.buffers())),flush=True)
    return vae
if __name__=="__main__":
    load_vae(torch.device("cpu"))
