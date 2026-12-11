import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch_npu
from tests.diffusion.distributed.test_vae_tile_runner_hunyuan import _tiny_hunyuan_vae
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.vae_tile_serving import setup_hunyuan_vae_tile_runner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _detach_vae_tile_runner, _vae_tile_runtime_of

out = Path(sys.argv[1])
device = torch.device("npu",0)
torch.npu.set_device(0)
torch.manual_seed(10)
torch.npu.manual_seed_all(10)
vae = _tiny_hunyuan_vae(device)
latent=torch.randn(1,16,1,8,8).to(device)
np.save(out/"input.npy",latent.cpu().numpy())
def save(name,x):
    y=x.detach().float().cpu()
    np.save(out/(name+".npy"),y.numpy())
    Image.fromarray(((y[0,:,0].permute(1,2,0).clamp(-1,1)+1)*127.5).round().byte().numpy()).save(out/(name+".png"))

worker=DiffusionWorker.__new__(DiffusionWorker)
worker.rank=0
worker.model_runner=SimpleNamespace(pipeline=SimpleNamespace(vae=vae))
record={"head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"device":torch.npu.get_device_name(0),"torch":torch.__version__,"torch_npu":torch_npu.__version__,"cases":[]}
with torch.inference_mode():
    expected=vae.spatial_tiled_decode(latent)
    save("native",expected)
for k,graph,isolated in [(1,True,False),(2,False,False),(1,True,True)]:
    worker.dedicated_vae_tile_process=isolated
    worker.od_config=OmniDiffusionConfig(vae_use_tiling=True,vae_tile_batch_size=k,vae_tile_graph=graph,enforce_eager=False)
    report=setup_hunyuan_vae_tile_runner(worker)
    label=f"K{k}-graph{int(graph)}-dedicated{int(isolated)}"
    with torch.inference_mode():
        actual=vae.spatial_tiled_decode(latent)
    save(label,actual)
    case=dict(k=k,graph=graph,dedicated=isolated,max_abs=float((actual-expected).abs().max()),admission=report)
    if report is None:
        assert graph and not isolated and k==1
    else:
        runner=vae.vae_tile_runner
        case["last_run"]=dict(runner.last_run)
        assert (runner.last_run["graph_batches"]>0)==graph
        with _vae_tile_runtime_of(worker).weight_mutation("test"):
            pass
        with torch.inference_mode():
            after=vae.spatial_tiled_decode(latent)
        torch.testing.assert_close(after,expected,rtol=1e-3,atol=1e-3)
        case["after_invalidation"]=dict(runner.last_run)
        _detach_vae_tile_runner(worker)
    torch.testing.assert_close(actual,expected,rtol=1e-3,atol=1e-3)
    record["cases"].append(case)
    (out/"results.json").write_text(json.dumps(record,indent=2)+"\n")
print("completed",len(record["cases"]),"cases")
