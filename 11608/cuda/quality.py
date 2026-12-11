#!/usr/bin/env python
"""Dump real Hunyuan tiny-decode quality comparisons for RFC #10537 PRs.

Saves openable PNGs + raw metrics JSON. Does not fabricate.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import torch
from PIL import Image

TZ = ZoneInfo("Asia/Shanghai")


def now_sh() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def git_sha(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def nvidia_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
        return out.splitlines()[0]
    except Exception as e:
        return f"nvidia-smi-failed:{e}"


def to_png(t: torch.Tensor, path: Path, scale: int = 32) -> dict:
    """Save CHW/BCHW/... float tensor as viewable PNG; return shape info."""
    x = t.detach().float().cpu()
    while x.ndim > 3 and x.shape[0] == 1:
        x = x.squeeze(0)
    # drop temporal dim if present: C,T,H,W -> C,H,W (take T=0) or mean
    if x.ndim == 4:
        # C,T,H,W
        x = x[:, 0]
    if x.ndim != 3:
        raise ValueError(f"unexpected image rank {tuple(x.shape)}")
    c, h, w = x.shape
    if c not in (1, 3):
        x = x[:3] if c > 3 else x.repeat(3, 1, 1)[:3]
        c = 3
    # map to [0,1] with shared min/max for fair visual compare
    lo = float(x.min())
    hi = float(x.max())
    if hi > lo:
        y = (x - lo) / (hi - lo)
    else:
        y = torch.zeros_like(x)
    arr = (y.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    if c == 1:
        img = Image.fromarray(arr[:, :, 0], mode="L")
    else:
        img = Image.fromarray(arr, mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    if scale > 1:
        big = img.resize((w * scale, h * scale), Image.NEAREST)
        big_path = path.with_name(path.stem + f"_x{scale}" + path.suffix)
        big.save(big_path)
    return {"path": str(path), "shape": [c, h, w], "value_min": lo, "value_max": hi, "scale": scale}


def side_by_side(paths: list[Path], out: Path, labels: list[str] | None = None) -> str:
    imgs = [Image.open(p).convert("RGB") for p in paths]
    # assume already same size or upscaled versions
    h = max(i.height for i in imgs)
    w = sum(i.width for i in imgs) + 8 * (len(imgs) - 1)
    canvas = Image.new("RGB", (w, h), (20, 20, 20))
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0))
        x += i.width + 8
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return str(out)


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    diff = (a - b).abs()
    return {
        "equal": bool(torch.equal(a, b)),
        "allclose_1e3": bool(torch.allclose(a, b, rtol=1e-3, atol=1e-3)),
        "mae": float(diff.mean()),
        "max_abs": float(diff.max()),
        "finite_a": bool(torch.isfinite(a).all()),
        "finite_b": bool(torch.isfinite(b).all()),
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
    }


def build_tiny_vae(device: torch.device):
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
        DistributedAutoencoderKLHunyuan,
    )

    class _ComponentHunyuanVAE(DistributedAutoencoderKLHunyuan):
        def init_distributed(self):
            self.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")

    vae = _ComponentHunyuanVAE.from_config(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": (32, 64),
            "layers_per_block": 1,
            "ffactor_spatial": 2,
            "ffactor_temporal": 1,
            "sample_size": 8,
            "sample_tsize": 1,
            "only_decoder": True,
        }
    )
    vae = vae.to(device=device, dtype=torch.float32)
    vae.eval()
    vae.use_spatial_tiling = True
    return vae


def dump_pr1_style(out_dir: Path, *, pr: str, repo: Path, seed: int = 0):
    from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner

    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(seed)
    z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)
    vae = build_tiny_vae(device)
    torch.save(z.detach().cpu(), out_dir / "input.pt")
    tasks, grid = vae.tile_split(z)

    # native per-tile decode + merge
    native_map = {task.tile_id: vae.tile_exec(task).detach().clone() for task in tasks}
    native_merged = vae.tile_merge(
        {task.grid_coord: native_map[task.tile_id] for task in tasks}, grid
    )

    record = {
        "pr": pr,
        "kind": "pr1_style_eager_runner_vs_native",
        "revision": git_sha(repo),
        "hardware": nvidia_name(),
        "device": str(device),
        "torch": torch.__version__,
        "seed": seed,
        "input": {
            "type": "randn_latent",
            "shape": list(z.shape),
            "dtype": str(z.dtype),
            "note": "tiny Hunyuan component decoder; not full HunyuanImage-3.0 weights",
        },
        "timestamp_asia_shanghai": now_sh(),
        "command": " ".join(sys.argv),
        "host": platform.node(),
        "cases": [],
        "images": {},
    }

    img_dir = out_dir / "images"
    native_info = to_png(native_merged, img_dir / "native_merged.png")
    record["images"]["native_merged"] = native_info

    for batch_size in (1, 2, 4):
        # fresh vae/runner per K to avoid attached-runner interaction
        torch.manual_seed(seed)
        z_k = z.detach().clone()
        vae_k = build_tiny_vae(device)
        vae_k.load_state_dict(vae.state_dict())
        tasks_k, grid_k = vae_k.tile_split(z_k)
        runner = VaeTileRunner(
            decoder_identity="hunyuan-image3-tiny",
            device=device,
            decode_fn=vae_k.decoder,
            contract=VaeTileContract(
                operation="decode",
                batching_safe=True,
                concurrent_safe=False,
                capture_safe=False,
                mutable_state="none",
                resident_weights=True,
                weight_generation=0,
            ),
            limits=VaeTileLimits(batch_size=batch_size),
        )
        vae_k.attach_vae_tile_runner(runner)
        runner_out = dict(runner.run(tasks_k))
        runner_merged = vae_k.tile_merge(
            {task.grid_coord: runner_out[task.tile_id] for task in tasks_k}, grid_k
        )
        optimized = vae_k.spatial_tiled_decode(z_k.detach().clone())
        m_native = metrics(runner_merged, native_merged)
        m_opt = metrics(optimized, native_merged)
        for actual in (runner_merged, optimized):
            torch.testing.assert_close(actual, native_merged, rtol=1e-4, atol=1e-5)
        case = {
            "K": batch_size,
            "assert_close_1e4_1e5": True,
            "vs_native_merged": m_native,
            "spatial_tiled_decode_vs_native": m_opt,
            "runner_last_run": getattr(runner, "last_run", None),
            "claim_check": {
                "K1_equals_native": (batch_size == 1 and m_native["equal"] and m_opt["equal"]),
                "Kgt1_finite": (batch_size > 1 and m_native["finite_a"] and m_opt["finite_a"]),
            },
        }
        tag = f"K{batch_size}"
        info = to_png(runner_merged, img_dir / f"runner_merged_{tag}.png")
        info_opt = to_png(optimized, img_dir / f"spatial_tiled_{tag}.png")
        case["images"] = {"runner_merged": info, "spatial_tiled": info_opt}
        record["cases"].append(case)

    # side-by-side K1 vs native (upscaled)
    sbs = side_by_side(
        [img_dir / "native_merged_x32.png", img_dir / "runner_merged_K1_x32.png"],
        img_dir / "side_by_side_native_vs_K1_x32.png",
    )
    record["images"]["side_by_side_native_vs_K1"] = sbs
    sbs2 = side_by_side(
        [
            img_dir / "native_merged_x32.png",
            img_dir / "runner_merged_K2_x32.png",
            img_dir / "runner_merged_K4_x32.png",
        ],
        img_dir / "side_by_side_native_K2_K4_x32.png",
    )
    record["images"]["side_by_side_native_K2_K4"] = sbs2

    out_path = out_dir / "record.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"wrote": str(out_path), "revision": record["revision"], "cases": len(record["cases"])}))
    return record


def dump_pr4_serving(out_dir: Path, *, repo: Path, seed: int = 0):
    from pytest_mock import MockerFixture
    import pytest
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.vae_tile_serving import setup_hunyuan_vae_tile_runner
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
    from unittest.mock import Mock

    device = torch.device("cuda", torch.accelerator.current_device_index())
    record = {
        "pr": "PR4#11860",
        "kind": "setup_hunyuan_vae_tile_runner_vs_native_tiles",
        "revision": git_sha(repo),
        "hardware": nvidia_name(),
        "device": str(device),
        "torch": torch.__version__,
        "seed": seed,
        "input": {
            "type": "randn_latent",
            "shape": [1, 16, 1, 8, 8],
            "dtype": "torch.float32",
            "note": "tiny Hunyuan component via setup_hunyuan_vae_tile_runner",
        },
        "timestamp_asia_shanghai": now_sh(),
        "command": " ".join(sys.argv),
        "host": platform.node(),
        "cases": [],
        "images": {},
        "e2e_note": "Owner e2e P=1/P=4 not executed in this dump script; see separate e2e status.",
    }
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    for batch_size, graph in ((2, False), (1, True)):
        torch.manual_seed(seed)
        vae = build_tiny_vae(device)
        worker = DiffusionWorker.__new__(DiffusionWorker)
        worker.rank = 0
        worker.dedicated_vae_tile_process = True
        worker.od_config = OmniDiffusionConfig(
            enforce_eager=False,
            model="x",
            vae_use_tiling=True,
            vae_tile_batch_size=batch_size,
            vae_tile_graph=graph,
        )
        worker.model_runner = Mock(pipeline=SimpleNamespace(vae=vae))
        # free-memory budget stub
        import vllm_omni.diffusion.vae_tile_serving as serving

        orig = serving.current_omni_platform.get_free_memory
        serving.current_omni_platform.get_free_memory = lambda *a, **k: 10**12
        try:
            report = setup_hunyuan_vae_tile_runner(worker)
        finally:
            serving.current_omni_platform.get_free_memory = orig

        z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)
        with torch.inference_mode():
            runner = vae.vae_tile_runner
            tasks, grid = vae.tile_split(z)
            run_out = dict(runner.run(tasks))
            native = {task.tile_id: vae.tile_exec(task).detach().clone() for task in tasks}
            tile_metrics = {
                str(tid): metrics(run_out[tid], native[tid]) for tid in native
            }
            mae_max = max(v["mae"] for v in tile_metrics.values())
            max_abs = max(v["max_abs"] for v in tile_metrics.values())
            merged = vae.tile_merge({task.grid_coord: run_out[task.tile_id] for task in tasks}, grid)
            native_merged = vae.tile_merge({task.grid_coord: native[task.tile_id] for task in tasks}, grid)
            m_merged = metrics(merged, native_merged)
        tag = f"K{batch_size}_graph{int(graph)}"
        info_r = to_png(merged, img_dir / f"serving_merged_{tag}.png")
        info_n = to_png(native_merged, img_dir / f"native_merged_{tag}.png")
        sbs = side_by_side(
            [img_dir / f"native_merged_{tag}_x32.png", img_dir / f"serving_merged_{tag}_x32.png"],
            img_dir / f"side_by_side_{tag}_x32.png",
        )
        case = {
            "K": batch_size,
            "graph": graph,
            "selected_n": runner.selected_n,
            "tile_mae_max": mae_max,
            "tile_max_abs_max": max_abs,
            "merged_vs_native": m_merged,
            "per_tile": tile_metrics,
            "images": {"serving_merged": info_r, "native_merged": info_n, "side_by_side": sbs},
            "runner_last_run": getattr(runner, "last_run", None),
        }
        record["cases"].append(case)

    out_path = out_dir / "record.json"
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"wrote": str(out_path), "revision": record["revision"], "cases": len(record["cases"])}))
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pr1", "pr2", "pr4"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    os.environ.setdefault("PYTHONPATH", str(repo))
    if args.mode in ("pr1", "pr2"):
        dump_pr1_style(out, pr=f"{args.mode.upper()}#{'11495' if args.mode=='pr1' else '11608'}", repo=repo, seed=args.seed)
    else:
        dump_pr4_serving(out, repo=repo, seed=args.seed)


if __name__ == "__main__":
    main()
