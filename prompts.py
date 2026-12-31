import base64
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

model, port, directory = sys.argv[1:]
prompts = [
    "A tiny blue sailboat",
    "An orange cat sitting on a wooden stool",
    "A cup of tea beside a book",
    "A red balloon in a blue sky",
    "A lighthouse at dusk",
    "Green apples on a ceramic plate",
    "A watercolor of a flower garden",
    "A poster reading HELLO in bold white letters",
]


def generate(index: int) -> str:
    response = requests.post(
        f"http://127.0.0.1:{port}/v1/images/generations",
        json={
            "model": model,
            "prompt": prompts[index],
            "seed": 42 + index,
            "size": "1024x1024",
            "n": 1,
            "true_cfg_scale": 1.0,
            "response_format": "b64_json",
        },
        timeout=180,
    )
    response.raise_for_status()
    raw = base64.b64decode(response.json()["data"][0]["b64_json"], validate=True)
    with Image.open(BytesIO(raw)) as image:
        if image.size != (1024, 1024) or image.format != "PNG":
            raise ValueError(f"Unexpected output for prompt {index}")
        pixels = image.convert("RGBA").tobytes()
    Path(directory, f"{index}.png").write_bytes(raw)
    return hashlib.sha256(pixels).hexdigest()


with ThreadPoolExecutor(max_workers=8) as pool:
    hashes = list(pool.map(generate, range(len(prompts))))
Path(directory, "rgba.json").write_text(json.dumps(hashes, indent=2) + "\n")
