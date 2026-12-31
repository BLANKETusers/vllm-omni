import torch
from tests.diffusion.models.qwen_image_21 import test_block_kv_cache_recompile as case

pytest_plugins = (case.__name__,)


def test_measure():
    results = []
    for mode in ("dense", "broadcast", "compile"):
        model = (
            case._tiny_transformer(1, enforce_eager=mode == "dense", weight_std=0.2)
            .bfloat16()
            .to("cuda")
        )
        if mode == "compile":
            case.regionally_compile(model, dynamic=True)
        outs = []
        rows = []

        def capture(m, args, kwargs, output):
            outs.append(output)
            p = kwargs["prepared_modulation"]
            rows.append(None if p is None else tuple(p[0].shape))

        with model.transformer_blocks[0].register_forward_hook(
            capture, with_kwargs=True
        ):
            case._prefill_and_decode(model)
        results.append(outs[-1].float())
        print("RESULT", mode, rows, outs[-1].shape)
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        ref, actual = results[i], results[j]
        delta = (ref - actual).abs()
        print(
            "RESULT",
            i,
            j,
            delta.max().item(),
            delta.mean().item(),
            (delta.norm() / ref.norm()).item(),
            (delta - torch.finfo(torch.bfloat16).eps * ref.abs()).max().item(),
        )
