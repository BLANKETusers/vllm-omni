import pytest
import torch
from tests.diffusion.models.qwen_image_21 import test_block_kv_cache_recompile as case

pytest_plugins = (case.__name__,)


@pytest.mark.parametrize("index", range(4))
def test_bypass(monkeypatch, index):
    original = case.regionally_compile

    def compile_then_corrupt(model, **opts):
        original(model, **opts)

        def corrupt(module, args, kw):
            rows = list(kw["prepared_modulation"])
            if rows[0].shape[1] == 1:
                value = rows[index]
                rows[index] = (
                    torch.ones_like(value)
                    if index in (0, 2)
                    else torch.zeros_like(value)
                )
                kw["prepared_modulation"] = tuple(rows)

        model.transformer_blocks[0].register_forward_pre_hook(corrupt, with_kwargs=True)
        return model

    monkeypatch.setattr(case, "regionally_compile", compile_then_corrupt)
    with pytest.raises(AssertionError, match="Tensor-likes are not close") as failure:
        case.test_compiled_cuda_decode_matches_eager()
    print("NEGATIVE", index, str(failure.value).replace("\n", " ")[:290], flush=True)
