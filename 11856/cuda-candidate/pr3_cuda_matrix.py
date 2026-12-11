import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
from time import perf_counter_ns
from tests.diffusion.distributed.test_vae_tile_backend_cuda import _contract, _prepare, _tiny_hunyuan_vae
from vllm_omni.diffusion.vae_tile_runner import VaeTileLimits, VaeTileRunner
from vllm_omni.platforms.cuda.vae_tile_backend import CudaVaeTileBackend

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
torch.cuda.set_device(0)
assert torch.cuda.device_count() >= 1
device = torch.device("cuda", 0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
latent = torch.randn(1, 16, 1, 8, 8).to(device)
vae = _tiny_hunyuan_vae(device)
tasks, grid = vae.tile_split(latent)
np.save(out / "conditioning_latent.npy", latent.cpu().numpy())
r = {
    "commit": sha, "model": "random-initialized HunyuanImage-3.0 tiny decoder fixture _tiny_hunyuan_vae",
    "dtype": "float32", "seed": 0, "input_shape": list(latent.shape),
    "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda_version": torch.version.cuda,
    "warmups": 2, "measured_repeats": 3, "tiles": len(tasks),
    "rtol": 1e-3, "atol": 1e-3, "cases": [],
}
def save(name, tensor):
    tensor = tensor.detach().cpu()
    np.save(out / (name + ".npy"), tensor.numpy())
    u8 = ((tensor[0, :, 0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    Image.fromarray(u8.numpy()).save(out / (name + ".png"))

def merged(outputs):
    return vae.tile_merge({t.grid_coord: outputs[t.tile_id].clone() for t in tasks}, grid)

with torch.no_grad():
    oracle = {task.tile_id: vae.tile_exec(task).detach().clone() for task in tasks}
    expected = merged(oracle)
    save("native", expected)
    for k, n, graph, opt_in in [(1,1,False,False),(1,2,False,False),(1,4,False,False),(1,2,True,False),
                                (2,1,False,False),(2,2,False,False),(2,2,True,True)]:
        label = f"k{k}-n{n}-g{int(graph)}"
        b = CudaVaeTileBackend(device, max_streams=n, enable_graph=graph)
        run = VaeTileRunner(decoder_identity=label, device=device, decode_fn=vae.decoder,
                            contract=_contract(concurrent_safe=n > 1, capture_safe=graph),
                            limits=VaeTileLimits(batch_size=k, max_streams=n), backend=b)
        case = dict(k=k, n=n, graph=graph)
        report = _prepare(run, [tasks], limit=2**30)
        comparisons = []
        elapsed_ms = []
        for repeat in range(5):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            run_out = dict(run.run(tasks))
            actual = merged(run_out)
            torch.cuda.synchronize()
            duration = (perf_counter_ns()-start)/1e6
            torch.testing.assert_close(actual, expected, rtol=r["rtol"], atol=r["atol"])
            tile_max = max((t - oracle[tid]).abs().max().item() for tid,t in run_out.items())
            for tid, value in run_out.items():
                torch.testing.assert_close(value, oracle[tid], rtol=r["rtol"], atol=r["atol"])
            if repeat >= 2:
                comparisons.append({"max_abs_merged": (actual - expected).abs().max().item(), "max_abs_tile": tile_max})
                elapsed_ms.append(duration)
        save(label, actual)
        case.update(selected_n=report.selected_n, streams_used=run.last_run["streams_used"],
                    mode=run.last_run["mode"],graph_batches=run.last_run["graph_batches"],
                    eager_batches=run.last_run["eager_batches"],capture_peak_bytes=run.last_run["capture_peak_bytes"], 
                    comparisons=comparisons,runner_and_merge_ms=elapsed_ms)
        assert (run.last_run["graph_batches"]>0) == graph
        run.close()
        r["cases"].append(case)
        print(case, flush=True)
r["sha256"] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*")) if f.suffix in (".png",".npy")}
(out / "results.json").write_text(json.dumps(r, indent=2)+"\n")
