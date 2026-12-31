import base64
import io
import sys
from pathlib import Path
import requests
from PIL import Image

model, port, out = sys.argv[1:]
root = Path(out)
prompts = [
    "A ceramic teapot on a wooden table, warm natural window light, detailed photograph.",
    "Change the sky to sunset colors. Keep the boat in place.",
    "Paint the sky at dawn in watercolor. Preserve the lighthouse.",
]
for i, prompt in enumerate(prompts[:2]):
    params = dict(
        prompt=prompt,
        model=model,
        seed=42,
        size="1024x1024",
        num_inference_steps=50,
        true_cfg_scale=1.0,
        response_format="b64_json",
    )
    url = f"http://127.0.0.1:{port}/v1/images/"
    if i == 0:
        res = requests.post(url + "generations", json=params, timeout=180)
    else:
        with (
            Path(__file__).resolve().parents[1]
            / "prbase"
            / ("0.png" if i == 1 else "4.png")
        ).open("rb") as stream:
            res = requests.post(
                url + "edits",
                data=params,
                files={"image": ("ref.png", stream, "image/png")},
                timeout=180,
            )
    if not res.ok:
        print(res.text[:400])
        res.raise_for_status()
    data = base64.b64decode(res.json()["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        print(i, image.size, image.mode)
        assert image.size == (1024, 1024)
    (root / f"{i + 8}.png").write_bytes(data)
