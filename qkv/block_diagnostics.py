"""Replay a compiled block with one modulation row and with dense copies."""

import hashlib
import json
import sys

import torch

from tests.diffusion.models.qwen_image_21 import test_block_kv_cache_recompile as case
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21TransformerBlock

pytest_plugins = (case.__name__,)


@torch.no_grad()
def test_compiled_block_broadcast() -> None:
    torch.manual_seed(42)
    tokens, prefix, heads, dim = 4096, 16, 32, 128
    width = heads * dim
    block = QwenImage21TransformerBlock(width, heads, dim).eval().to("cuda", torch.bfloat16)
    for param in block.parameters():
        if param.ndim > 1:
            param.normal_(std=0.01)
        else:
            param.fill_(1.0)
    hidden = torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16)
    modulation = hidden.new_empty(1, 1, width * 4).normal_()
    scale1, gate1, scale2, gate2 = modulation.chunk(4, -1)
    rows = (1 + scale1, gate1.tanh(), 1 + scale2, gate2.tanh())
    dense = tuple(x.expand(1, tokens, width).contiguous() for x in rows)
    angles = torch.randn(tokens, dim // 2, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    key, value = hidden.new_empty(2, 1, prefix, heads, dim).normal_().unbind(0)
    before = (key.clone(), value.clone())
    cache = {"cond": {"key": key, "value": value}}
    compiled = torch.compile(block, dynamic=True, fullgraph=True)
    expected = compiled(hidden, modulation, freqs, kv_cache=cache, prepared_modulation=dense)
    actual = compiled(hidden, modulation, freqs, kv_cache=cache, prepared_modulation=rows)
    assert actual.shape == (1, tokens, width)
    torch.testing.assert_close((key, value), before, rtol=0, atol=0)
    def digest(tensor: torch.Tensor) -> str:
        return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    delta = actual.float() - expected.float()
    print("BLOCK_RESULT", json.dumps({
        "dense_sha256": digest(expected),
        "broadcast_sha256": digest(actual),
        "different": torch.count_nonzero(delta).item(),
        "total": delta.numel(),
        "max_abs": delta.abs().max().item(),
        "rms": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / expected.float().norm()).item(),
    }, allow_nan=False), file=sys.stdout)
