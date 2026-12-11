import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch_npu
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import DistributedAutoencoderKLHunyuan

class TinyHunyuan(DistributedAutoencoderKLHunyuan):
    def init_distributed(self):
        self.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")

out, revision = Path(sys.argv[1]), sys.argv[2]
base = revision == "upstream-check"
device = torch.device("npu:0")
torch.npu.set_device(0)
assert torch.npu.device_count() == 1
from safetensors import safe_open
from collections import defaultdict
from PIL import ImageOps

root = Path(os.environ["HUNYUAN_CKPT"])
cfg = json.loads((root/"config.json").read_text())["vae"]
index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
by_shard = defaultdict(list)
for name, shard in index.items():
    if name.startswith("vae."):
        by_shard[shard].append(name)
weights = hashlib.sha256()
state = {}
for shard, names in sorted(by_shard.items()):
    with safe_open(str(root/shard),framework="pt",device="cpu") as f:
        for name in sorted(names):
            tensor = f.get_tensor(name)
            state[name[4:]] = tensor
            weights.update(name.encode())
            weights.update(tensor.view(torch.uint8).numpy().data)
weights = weights.hexdigest()
with torch.device("meta"):
    vae = TinyHunyuan.from_config(cfg)
vae.load_state_dict(state,strict=True,assign=True)
del state
vae = vae.to(device=device,dtype=torch.bfloat16).eval()
vae.use_spatial_tiling = True
source = Path("tests/assets/hunyuan_image3/hunyuan_image_instruct_ref.png")
if base:
    pixels = ImageOps.fit(Image.open(source).convert("RGB"),(768,768))
    pixels.save(out/"conditioning.png")
    pixels = torch.from_numpy(np.array(pixels)).permute(2,0,1).unsqueeze(0).unsqueeze(2).float()/127.5-1
    with torch.inference_mode():
        latent = vae.encode(pixels.to(device=device,dtype=torch.bfloat16)).latent_dist.mean
    np.save(out/"input.npy",latent.detach().float().cpu().numpy())
else:
    assert json.loads((out/"base.json").read_text())["weights_sha256"] == weights
latent = torch.from_numpy(np.load(out/"input.npy")).to(device=device,dtype=torch.bfloat16)
cases = {"native":None}
if not base:
    from tests.diffusion.distributed.test_vae_tile_runner_hunyuan import _attach_runner
    for k in (1,2,4):
        cases[f"K{k}"] = _attach_runner(vae,batch_size=k)
samples = {k:[] for k in cases}
comparison = {}
with torch.inference_mode():
    for r in range(5):
        order = list(cases)
        for label in order[r % len(order):] + order[:r % len(order)]:
            if not base:
                vae.attach_vae_tile_runner(cases[label])
            torch.npu.synchronize()
            start = perf_counter_ns()
            result = vae.spatial_tiled_decode(latent)
            torch.npu.synchronize()
            duration = (perf_counter_ns()-start)/1e6
            if r >= 2:
                samples[label].append(duration)
            if r == 0:
                result = result.detach().float().cpu().numpy()
                name = ("upstream" if base else "candidate") + "-" + label
                np.save(out/(name+".npy"),result)
                ref = np.load(out/"upstream-native.npy")
                delta = np.abs(result - ref)
                comparison[label] = dict(max_abs=float(delta.max()),mae=float(delta.mean()),exact=bool(np.array_equal(result,ref)),close=bool(np.allclose(result,ref,rtol=1e-4,atol=1e-5)))
                lo, hi = float(ref.min()),float(ref.max())
                rgb = (result[0,:,0].transpose(1,2,0)*0.5+0.5).clip(0,1)
                Image.fromarray((rgb*255).round().astype("uint8")).save(out/(name+".png"))
record = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),weights_sha256=weights,
          device=torch.npu.get_device_name(0), torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),
          cann=os.getenv("ASCEND_HOME_PATH"),input_shape=list(latent.shape),local_tiles=len(vae.tile_split(latent)[0]),
          input_source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),fixture="HunyuanImage-3.0-Instruct checkpoint 2ec2c78 VAE, bfloat16 reconstruction",checkpoint=root.name,
          comparison=comparison,rtol=1e-4,atol=1e-5,warmups=2,raw_ms=samples,median_ms={k:statistics.median(v) for k,v in samples.items()})
(out/("base.json" if base else "candidate.json")).write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps({key:record[key] for key in ("commit","device","comparison","median_ms")}))
assert all(np.isfinite(x["mae"]) for x in comparison.values())
