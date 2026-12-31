"""Compare the candidate against the merge base and row broadcast on decoded RGBA samples."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tests.e2e.accuracy.helpers import compute_image_ssim_psnr


def compare(folder: Path, reference: str, index: int) -> dict:
    inputs = [folder / version / f"{index}.png" for version in (reference, "next13485")]
    with Image.open(inputs[0]) as ref, Image.open(inputs[1]) as pred:
        for image in (ref, pred):
            image.load()
            if (
                image.size != (1024, 1024)
                or image.mode != "RGBA"
                or image.format != "PNG"
            ):
                raise ValueError(f"Invalid output format in {inputs}")
        ssim, psnr = compute_image_ssim_psnr(
            prediction=pred, reference=ref, compare_mode="RGBA"
        )
        alpha_diff = (
            np.asarray(pred, dtype=np.float32)[..., 3]
            - np.asarray(ref, dtype=np.float32)[..., 3]
        )
        return {
            "sample": index,
            "task": "text-to-image" if index < 9 else "edit",
            "reference_png_sha256": hashlib.sha256(inputs[0].read_bytes()).hexdigest(),
            "candidate_png_sha256": hashlib.sha256(inputs[1].read_bytes()).hexdigest(),
            "pixel_equal": pred.tobytes() == ref.tobytes(),
            "ssim": ssim,
            "psnr_db": psnr if np.isfinite(psnr) else "inf",
            "alpha_mae": float((np.abs(alpha_diff) / 255).mean()),
        }


if __name__ == "__main__":
    torch.set_num_threads(3)
    folder = Path(sys.argv[1])
    ids = (8, 9) if folder.name == "standard" else range(11)
    results = {
        ref: [compare(folder, ref, i) for i in ids] for ref in ("prbase", "prhead")
    }
    print(json.dumps(results, indent=2, allow_nan=False))
