import json
import sys
from pathlib import Path
import torch
from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import HunyuanImage3RotaryEmbedding

arm, folder = sys.argv[1:]
root = Path(folder)
generator = torch.Generator(device='cpu').manual_seed(9421)
device = torch.device('cuda', 0)
rope = HunyuanImage3RotaryEmbedding(64).to(device)
cells = {}
for count in [1, 13]:
    for three_axis in [False, True]:
        pos = torch.arange(count, device=device)
        if three_axis:
            pos = torch.stack((pos, pos + 7, pos * 3 + 19))
        for dtype in [torch.bfloat16, torch.float16, torch.float32]:
            q_size, kv_size = 8 * 64, 2 * 64
            qkv = torch.randn(count, q_size + 2 * kv_size, generator=generator).to(device, dtype=dtype)
            q, k, v = qkv.split([q_size, kv_size, kv_size],dim=-1)
            if arm == 'stock':
                q_out, k_out = rope(pos, q, k)
                v_out = v
            elif arm == '95':
                q_out, k_out = rope(rope.cos_sin(pos), q, k)
                v_out = v
            else:
                q_out, k_out, v_out = rope.apply_packed(rope.prepare_factors(pos, dtype), qkv, q_size, kv_size)
                assert q_out.is_contiguous() and k_out.is_contiguous() and v_out.data_ptr() == v.data_ptr()
            key = f"{count}_{int(three_axis)}_{dtype}"
            cells[key] = [tensor.cpu() for tensor in (q_out, k_out, v_out)]
torch.save(cells, root / f"{arm}-cuda-outputs.pt")
ref = torch.load(root / 'stock-cuda-outputs.pt', weights_only=True)
exact = {key: all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(v, ref[key])) for key, v in cells.items()}
out = {'arm':arm, 'gpu':torch.cuda.get_device_name(device), 'torch':torch.__version__, 'cells':exact}
(root / f"{arm}-cuda-check.json").write_text(json.dumps(out, indent=2))
assert all(exact.values()), out
