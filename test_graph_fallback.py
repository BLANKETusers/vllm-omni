from unittest.mock import patch

import torch

from tests.diffusion.models.qwen_image_21 import test_block_kv_cache_recompile as case
from vllm_omni.diffusion.data import OmniDiffusionConfig

pytest_plugins = (case.__name__,)


def test_cuda_graph_fallback_keeps_token_rows() -> None:
    config = OmniDiffusionConfig(enforce_eager=False, enable_cuda_graph_decode=True)
    with patch.object(case, "OmniDiffusionConfig", return_value=config):
        model = case._tiny_transformer(1).bfloat16().to("cuda")
    assert model.enable_cuda_graph_decode
    block = model.transformer_blocks[0]
    with (
        patch.object(model._decode_graph_manager, "try_decode", return_value=None) as replay,
        patch.object(block, "forward", wraps=block.forward) as forward,
    ):
        case._prefill_and_decode(model)

    replay.assert_called_once()
    prefill, decode = forward.call_args_list
    assert prefill.kwargs["prepared_modulation"][0].shape[1] == 6
    rows = decode.kwargs["modulation"].chunk(4, dim=-1)
    mask = decode.kwargs["target_token_mask"]
    prepared = decode.kwargs["prepared_modulation"]
    for i, (row, actual) in enumerate(zip(rows, prepared, strict=True)):
        assert actual.shape[1] == 4
        selected = case._select_modulation_rows(row, mask)
        expected = 1 + selected if i % 2 == 0 else selected.tanh()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
