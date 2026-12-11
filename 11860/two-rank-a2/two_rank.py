import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch_npu

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import DistributedAutoencoderKLHunyuan
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, destroy_distributed_environment
from vllm_omni.diffusion.vae_tile_serving import setup_hunyuan_vae_tile_runner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _detach_vae_tile_runner

rank = int(os.environ["LOCAL_RANK"])
assert int(os.environ["WORLD_SIZE"]) == 2 and torch.npu.device_count() == 2
device = torch.device("npu", rank)
torch.npu.set_device(device)
init_distributed_environment(world_size=2, rank=rank, local_rank=rank, backend="hccl")
out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
torch.manual_seed(10)
vae = DistributedAutoencoderKLHunyuan.from_config(dict(in_channels=3,out_channels=3,latent_channels=16,block_out_channels=(32,64),layers_per_block=1,ffactor_spatial=2,ffactor_temporal=1,sample_size=8,sample_tsize=1,only_decoder=True)).to(device).eval()
vae.use_spatial_tiling = True
vae.set_parallel_size(2)
assert vae.is_distributed_enabled()
latent = torch.randn(1,16,1,8,8).to(device)
def save(label, value):
    array=value.detach().cpu().float().numpy()
    np.save(out/f"{label}-rank{rank}.npy",array)
    if rank == 0:
        Image.fromarray(np.rint((np.clip(array[0,:,0].transpose(1,2,0),-1,1)+1)*127.5).astype(np.uint8)).save(out/f"{label}.png")
record=dict(head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),rank=rank,world=2,backend=str(torch.distributed.get_backend(vae.distributed_executor.group)),device=torch.npu.get_device_name(rank),torch=torch.__version__,torch_npu=torch_npu.__version__,cases=[])
worker=DiffusionWorker.__new__(DiffusionWorker)
worker.rank=rank
worker.dedicated_vae_tile_process=True
worker.model_runner=SimpleNamespace(pipeline=SimpleNamespace(vae=vae))
try:
    with torch.inference_mode():
        np.save(out/f"latent-rank{rank}.npy",latent.cpu().numpy())
        baseline=vae.spatial_tiled_decode(latent)
        save("native",baseline)
        for k,graph in [(2,False),(1,True)]:
            worker.od_config=OmniDiffusionConfig(vae_use_tiling=True,vae_tile_batch_size=k,vae_tile_graph=graph,enforce_eager=False)
            report=setup_hunyuan_vae_tile_runner(worker)
            assert report and not report["failed"]
            actual=vae.spatial_tiled_decode(latent)
            name=f"k{k}-graph{int(graph)}"
            last=dict(vae.vae_tile_runner.last_run)
            save(name,actual)
            record["cases"].append(dict(name=name,report=report,last_run=last,exact=torch.equal(actual,baseline),max_abs=float((actual-baseline).abs().max())))
            (out/f"rank{rank}.json").write_text(json.dumps(record,indent=2)+"\n")
            torch.testing.assert_close(actual,baseline,rtol=1e-3,atol=1e-3)
            _detach_vae_tile_runner(worker)
    torch.distributed.barrier()
finally:
    destroy_distributed_environment()
