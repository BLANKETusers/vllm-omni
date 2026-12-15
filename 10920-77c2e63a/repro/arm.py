import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def run():
    import numpy as np
    import torch
    import vllm_omni
    import yaml
    from tests.e2e.accuracy.test_hunyuan_image3_moe_lora import test_hunyuan_image3_dit_moe_lora_generation
    from tests.helpers.runtime import OmniRunner
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.lora.request import LoRARequest

    out = Path(sys.argv[2]).resolve()
    out.mkdir()
    arm = sys.argv[1]
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    assert Path(vllm_omni.__file__).resolve().parent.parent == Path.cwd()
    assert torch.cuda.device_count() == 4
    meta = dict(arm=arm, sha=sha, source=vllm_omni.__file__, model=os.environ['HUNYUAN_IMAGE3_MODEL'], devices=os.environ['CUDA_VISIBLE_DEVICES'], torch=version('torch'), vllm=version('vllm'), gpus=[torch.cuda.get_device_name(i) for i in range(4)])
    import vllm_omni.diffusion.vllm_config as config_module
    import vllm_omni.lora.manager as manager_module
    import vllm_omni.lora.binding as binding_module
    for mod in (config_module, manager_module, binding_module):
        path=Path(mod.__file__).resolve()
        name=str(path.relative_to(Path.cwd()))
        expected=subprocess.check_output(['git','show',f'{sha}:{name}'])
        assert expected == path.read_bytes(), f'wrong source file for {mod.__name__}: {path}'
    meta.update(torch_cuda=torch.version.cuda, diffusers=version('diffusers'), flashinfer=version('flashinfer-python'), source_test_sha256=hashlib.sha256(Path(test_hunyuan_image3_dit_moe_lora_generation.__code__.co_filename).read_bytes()).hexdigest())
    (out/'env.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    if arm.startswith("candidate-"):
        test_hunyuan_image3_dit_moe_lora_generation(out, enable_moe_lora=arm == "candidate-opt-in")
    else:
        test_hunyuan_image3_dit_moe_lora_generation(out)
    hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}
    (out/'checksums.json').write_text(json.dumps(hashes,indent=2))
    print(f'PASSED {arm}: {hashes}',flush=True)


if __name__ == '__main__':
    run()
