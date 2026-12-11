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
torch.manual_seed(73)
torch.npu.manual_seed_all(73)
vae = TinyHunyuan.from_config(dict(in_channels=3,out_channels=3,latent_channels=16,block_out_channels=(32,64),
            layers_per_block=1,ffactor_spatial=2,ffactor_temporal=1,sample_size=8,sample_tsize=1,only_decoder=True))
weights = hashlib.sha256(b"".join(p.detach().contiguous().numpy().tobytes() for p in vae.parameters())).hexdigest()
vae = vae.to(device).eval()
vae.use_spatial_tiling = True
latent = torch.randn(1,16,1,8,8, generator=torch.Generator().manual_seed(317))
if base:
    np.save(out/"input.npy",latent.numpy())
else:
    assert np.array_equal(latent.numpy(),np.load(out/"input.npy"))
    assert json.loads((out/"base.json").read_text())["weights_sha256"] == weights
latent = latent.to(device)
cases = {"native":None}
if not base:
    from tests.diffusion.distributed.test_vae_tile_runner_hunyuan import _attach_runner
    from vllm_omni.diffusion.vae_tile_runtime import VaeTileRuntime
    from vllm_omni.diffusion.vae_tile_admission import VaeTileBudget
    reports = {}
    for k in (1,2,4):
        runner = _attach_runner(vae,batch_size=k)
        runtime = VaeTileRuntime()
        runtime.register(runner, lambda: [vae.tile_split(latent)[0]])
        runtime.set_budget(VaeTileBudget(1024**3,128*1024**2))
        report = runtime.prepare()
        assert not report["failed"] and runner.selected_n == 1
        reports[str(k)] = report
        cases[f"K{k}"] = runner
    (out/"admission.json").write_text(json.dumps(reports,indent=2)+"\n")
samples = {k:[] for k in cases}
comparison = {}
within_process = {}
with torch.inference_mode():
    for r in range(9):
        order = list(cases)
        for label in order[r % len(order):] + order[:r % len(order)]:
            if not base:
                vae.attach_vae_tile_runner(cases[label])
            torch.npu.synchronize()
            start = perf_counter_ns()
            result = vae.spatial_tiled_decode(latent)
            torch.npu.synchronize()
            duration = (perf_counter_ns()-start)/1e6
            if r >= 3:
                samples[label].append(duration)
            if r == 0:
                result = result.detach().float().cpu().numpy()
                name = ("upstream" if base else "candidate") + "-" + label
                np.save(out/(name+".npy"),result)
                ref = np.load(out/"upstream-native.npy")
                delta = np.abs(result - ref)
                comparison[label] = dict(max_abs=float(delta.max()),mae=float(delta.mean()),exact=bool(np.array_equal(result,ref)),close=bool(np.allclose(result,ref,rtol=1e-4,atol=1e-5)))
                local = ref if base else np.load(out/"candidate-native.npy")
                err = np.abs(result-local)
                within_process[label] = dict(max_abs=float(err.max()),mae=float(err.mean()),exact=bool(np.array_equal(result,local)),close=bool(np.allclose(result,local,rtol=1e-4,atol=1e-5)))
                lo, hi = float(ref.min()),float(ref.max())
                rgb = ((result[0,:,0].transpose(1,2,0)-lo)/(hi-lo)).clip(0,1)
                Image.fromarray((rgb*255).round().astype("uint8")).save(out/(name+".png"))
record = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),weights_sha256=weights,
          device=torch.npu.get_device_name(0), torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),
          cann=os.getenv("ASCEND_HOME_PATH"),input_shape=list(latent.shape),local_tiles=len(vae.tile_split(latent)[0]),
          input_seed=317,weights_seed=73,fixture="randomly initialized tiny HunyuanImage3 decoder; float32",
          comparison=comparison,within_process=within_process,rtol=1e-4,atol=1e-5,warmups=3,raw_ms=samples,median_ms={k:statistics.median(v) for k,v in samples.items()})
(out/("base.json" if base else "candidate.json")).write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps({key:record[key] for key in ("commit","device","comparison","median_ms")}))
assert all(x["close"] for x in within_process.values())
