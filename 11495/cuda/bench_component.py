import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import torch

from quality import build_tiny_vae

parser = argparse.ArgumentParser()
parser.add_argument("--repo", required=True, type=Path)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve()))
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

torch.manual_seed(0)
device = torch.device("cuda", 0)
vae = build_tiny_vae(device)
latent = torch.load(args.out / "input.pt", weights_only=True).to(device)
variants = {"native": None}
for k in (1, 2, 4):
    variants[f"K{k}"] = VaeTileRunner(
        decoder_identity="tiny-hunyuan-component", device=device, decode_fn=vae.decoder,
        contract=VaeTileContract(operation="decode", batching_safe=True, concurrent_safe=False, capture_safe=False,
                                 mutable_state="none", resident_weights=True, weight_generation=0),
        limits=VaeTileLimits(batch_size=k),
    )
order = list(variants)
samples = {case: [] for case in variants}
reference = None
with torch.inference_mode():
    for repeat in range(13):
        for name in order[repeat % 4:] + order[:repeat % 4]:
            vae.attach_vae_tile_runner(variants[name])
            torch.cuda.synchronize(device)
            start = perf_counter_ns()
            result = vae.spatial_tiled_decode(latent)
            torch.cuda.synchronize(device)
            elapsed = (perf_counter_ns() - start) / 1e6
            if reference is None:
                reference = result.detach().clone()
            torch.testing.assert_close(result, reference, rtol=1e-4, atol=1e-5)
            if repeat >= 3:
                samples[name].append(elapsed)
record = {"head": subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.repo,text=True).strip(),
          "hardware":torch.cuda.get_device_name(device), "torch":str(torch.__version__),
          "device_visibility":os.environ.get("CUDA_VISIBLE_DEVICES"), "seed":0,"shape":list(latent.shape),
          "fixture":"synthetic tiny Hunyuan decoder with identical weights across arms",
          "boundary":"spatial_tiled_decode, synchronized wall clock, three warmups, ten rotated measurements",
          "milliseconds":samples,"median_ms":{name:statistics.median(values) for name,values in samples.items()}}
(args.out / "timings.json").write_text(json.dumps(record,indent=2)+"\n")
print(record["median_ms"])
