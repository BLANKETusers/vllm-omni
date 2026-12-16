import base64
import hashlib
import io
import json
import time

from PIL import Image

prompts = [
    "A blue porcelain teapot on a maple kitchen table by a window. Studio product photo.",
    "A yellow bicycle parked by a sandstone wall, warm afternoon light, detailed photograph.",
    "A small wooden sailboat on a turquoise lake surrounded by pine trees, soft watercolor.",
    "A white ceramic vase of sunflowers on a walnut table near a bright window.",
    "A red cable car climbing a hill through green meadows, landscape photograph.",
]
edits = [
    "Change the teapot to emerald green, keeping the table and lighting unchanged.",
    "Add a porcelain cup to the right of the teapot. Preserve the rest of the scene.",
    "Place two fresh lemons next to the teapot, keeping the same camera angle.",
    "Change the maple table to a white marble countertop. Keep the teapot unchanged.",
    "Render the scene in a soft watercolor style, preserving the composition.",
]


def measure(session, address, model, dest, args):
    reference = dest.parent / "conditioning.png"

    def request(kind, i, r, warm=False):
        label = f"{'warm' if warm else 'test'}-{r}-{i}-{kind}"
        prompt = (prompts if kind == "generate" else edits)[i % len(prompts)]
        endpoint = "/v1/images/" + ("generations" if kind == "generate" else "edits")
        fields = {
            "model": model,
            "prompt": prompt,
            "size": "1024x1024",
            "n": 1,
            "response_format": "b64_json",
            "num_inference_steps": 8,
            "guidance_scale": 2.5,
            "seed": 42 + i,
            "bot_task": "none",
            "sys_type": "en_unified",
            "return_stage_metrics": True,
        }
        if kind == "generate":
            kwargs = {"json": fields}
        else:
            payload = reference.read_bytes()
            kwargs = {
                "data": {k: str(v) for k, v in fields.items()},
                "files": {"image": ("teapot.png", payload, "image/png")},
            }
        t = time.perf_counter_ns()
        resp = session.post(address + endpoint, timeout=600, **kwargs)
        ms = (time.perf_counter_ns() - t) / 1e6
        if not resp.ok:
            raise RuntimeError(f"{label} HTTP {resp.status_code}: {resp.text[:1400]}")
        reply = resp.json()
        assert len(reply["data"]) == 1
        raw = base64.b64decode(reply["data"][0]["b64_json"])
        image = Image.open(io.BytesIO(raw))
        image.load()
        assert image.size == (1024, 1024), image.size
        if not reference.exists() and kind == "generate":
            reference.write_bytes(raw)
        (dest / (label + ".png")).write_bytes(raw)
        metrics = reply.get("metrics") or {}
        obs = {
            "arm": dest.name,
            "kind": kind,
            "round": r,
            "index": i,
            "warm": warm,
            "request_id": label,
            "prompt": prompt,
            "seed": 42 + i,
            "e2e_ms": ms,
            "bytes": len(raw),
            "size": list(image.size),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "input_sha256": hashlib.sha256(payload).hexdigest()
            if kind == "edit"
            else None,
            "metrics": metrics,
        }
        with open(dest / "raw.jsonl", "a") as f:
            print(json.dumps(obs), file=f)
        vae = {
            k: round(float(v) * 1e3, 3)
            for k, v in (metrics.get("stage_durations") or {}).items()
            if "vae." in k and isinstance(v, (float, int))
        }
        print(
            dest.name,
            label,
            round(ms, 1),
            vae,
            metrics.get("peak_memory_mb"),
            flush=True,
        )

    for i in range(args.warm):
        request("generate", i, 0, True)
        request("edit", i, 0, True)
    for r in range(1, args.passes + 1):
        order = list(range(args.samples))
        if not r % 2:
            order.reverse()
        for i in order:
            for kind in ("generate", "edit") if r % 2 else ("edit", "generate"):
                request(kind, i, r)
