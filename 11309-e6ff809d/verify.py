"""Run with python verify.py [vllm-omni-checkout]."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

here = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else None
read = lambda f: json.loads((here / f).read_bytes())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
results = read("results.json")
assert results["head"] == read("environment.json")["online"]["head"] == read("environment.json")["offline"]["head"] == "e6ff809de59b8e6e0017b059320a50cc76290115"
assert set(results["runs"]) == {"online", "offline"}
thresholds = {"ssim": 0.23, "psnr": 12.5, "clip_score": 90, "cot_semantic_sim": 0.9, "text_prefix_match_count": 10}
assert results["thresholds"] == thresholds
if source:
    for path, expected in read("sources.json").items():
        assert digest(source / path) == expected
    import math
    from PIL import ImageChops, ImageStat
    ref = (source / "tests/assets/hunyuan_image3/hunyuan_image_distill_cot_ref.txt").read_text(encoding="utf-8")
    ref_image = Image.open(source / "tests/assets/hunyuan_image3/hunyuan_image_distill_ref.png").convert("RGB")
for mode, case in results["runs"].items():
    assert case["pytest_exit"] == 0 and case["pytest_cases_passed"] == 1
    assert case["test"] == "test_hunyuan_image3_ar_tp2_dit_tp2_it2i_" + mode
    assert all(case["metrics"][k] >= t for k, t in thresholds.items())
    for filename, expected in case["artifacts"].items():
        assert digest(here / filename) == expected
    with Image.open(here / f"image_{mode}.png") as im:
        assert im.size == (1280, 720)
        im.verify()
    text = (here / f"cot_{mode}.txt").read_text(encoding="utf-8")
    assert len(case["required_markers"]) == 7 and all(m in text for m in case["required_markers"])
    if source:
        actual_image = Image.open(here / f"image_{mode}.png").convert("RGB")
        stat = ImageStat.Stat(ImageChops.difference(ref_image, actual_image))
        mse = sum(stat.sum2) / sum(stat.count)
        psnr = 10 * math.log10(255 * 255 / mse)
        assert abs(psnr - case["metrics"]["psnr"]) < 1e-4
        print(mode, "recomputed PSNR", psnr)
        n = 0
        for actual, expected in zip(text, ref):
            if actual != expected:
                break
            n += 1
        assert n == case["metrics"]["text_prefix_match_count"]
    print(mode, "verified")
