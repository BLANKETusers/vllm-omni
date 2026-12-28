import asyncio
import os
import time
import json
import aiohttp
import statistics
import urllib.request
from pathlib import Path

root = Path(os.environ["SWITCH_DIR"])
url = "http://127.0.0.1:" + os.environ["PORT"]
ps = json.loads(Path(os.environ["PROMPTS"]).read_text())


async def run():
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=120)
    ) as session:

        async def one(i, phase):
            body = dict(
                model=os.environ["MODEL"],
                prompt=ps[i],
                seed=42 + i,
                n=1,
                response_format="b64_json",
                size="512x512",
                num_inference_steps=20,
                return_stage_metrics=True,
            )
            t = time.perf_counter()
            async with session.post(
                url + "/v1/images/generations", json=body
            ) as response:
                response.raise_for_status()
                data = await response.json()
                end = time.perf_counter()
            assert data["data"][0]["b64_json"].startswith("iVBOR")
            m = data["metrics"]
            s = next(iter(m["stage_metrics"].values()))
            row = dict(
                phase=phase,
                i=i,
                e2e=(end - t) * 1000,
                stage=s["stage_gen_time_ms"],
                step=s["denoise_step_latency_ms"],
                peak=m["peak_memory_mb"],
                q=s["scheduler_queue_wait_ms"],
                enc="QwenImage21Pipeline.text_encoder.forward" in m["stage_durations"],
            )
            return row

        for i in range(10):
            await one(i, "warm")
        for j, variant in enumerate(
            ["main", "patch", "patch", "main", "patch", "main", "main", "patch"]
        ):
            phase = str(j) + "-" + variant
            tmp = root / "switch.tmp"
            tmp.write_text(phase)
            tmp.replace(root / "switch")
            for _ in range(200):
                await asyncio.sleep(0.1)
                if (root / "ready").exists():
                    ack = (root / "ready").read_text()
                    if ack == phase:
                        break
                    assert ack != "error"
            else:
                raise RuntimeError("pump not ready")
            await one(9, "settle")
            t = time.perf_counter()
            rows = [await one(i + (j // 2 % 2) * 5, phase) for i in range(5)]
            sec = time.perf_counter() - t
            with (root / "cross.jsonl").open("a") as log:
                print(json.dumps(dict(sec=sec, rows=rows)), file=log)
            print(
                phase,
                round(5 / sec, 5),
                *[
                    round(statistics.mean(r[k] for r in rows), 2)
                    for k in ["e2e", "step", "stage"]
                ],
                flush=True,
            )
        (root / "switch").write_text("exit")


for k in range(780):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as res:
            if res.status == 200:
                break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("health failed")
print("ready", flush=True)
asyncio.run(run())
print("COMPLETE", flush=True)
