import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tests.e2e.accuracy.helpers import compute_image_ssim_psnr

torch.set_num_threads(3)
root = Path(sys.argv[1])
results = []
for index in range(11):
    paths = [root / version / f"{index}.png" for version in ("prbase", "prhead")]
    with Image.open(paths[0]) as ref, Image.open(paths[1]) as pred:
        for image in (ref,pred):
            image.load()
            assert image.size == (1024,1024) and image.mode == "RGBA" and image.format == "PNG"
        ssim,psnr = compute_image_ssim_psnr(prediction=pred,reference=ref,compare_mode="RGBA")
        alpha = np.abs(np.asarray(pred, dtype=np.float32)[..., 3] - np.asarray(ref, dtype=np.float32)[..., 3]) / 255
        results.append(dict(sample=index, task="text-to-image" if index<9 else "edit",
            base_png_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest(),
            head_png_sha256=hashlib.sha256(paths[1].read_bytes()).hexdigest(),
            pixel_equal=pred.tobytes()==ref.tobytes(),ssim=ssim,
            psnr_db=psnr if np.isfinite(psnr) else "inf", alpha_mae=float(alpha.mean())))
print(json.dumps(results,indent=2,allow_nan=False))
