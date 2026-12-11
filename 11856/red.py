import json
import torch
import torch_npu
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend

torch.npu.set_device(0)
assert torch.npu.device_count() == 1
device = torch.device("npu",0)
backend = NpuVaeTileBackend(device, max_streams=3, enable_graph=True)
example = torch.zeros(1,device=device)
signature = (tuple(example.shape),example.dtype,str(device))
backend.open(3)
def decode(x):
    return x+1
with DeviceSubmissionGate().authorize_capture("pre-fix parity") as auth:
    backend.capture_replicas({signature:example},decode,{signature:2},authorization=auth)
h0 = backend.submit(0,decode,example+2)
h2 = backend.submit(2,decode,example+3)
backend.synchronize()
observed = sorted(rep.static_input.item() for rep in backend._graphs[signature])
print(json.dumps({"global_slots":[0,2], "expected_static_inputs":[2,3], "observed_static_inputs":observed,
                  "normal_output":[backend.finish(h0).item(),backend.finish(h2).item()]}),flush=True)
assert observed != [2,3], "expected baseline replica collision"
backend.release("done")
