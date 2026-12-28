"""Replay the SP4 HTTP workloads against one running vLLM-Omni server."""

import argparse
import asyncio
import base64
import hashlib
import json
import statistics
import time
from pathlib import Path

import aiohttp


async def run(payloads, url, log, output):
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300)
    ) as session:
        for rnd, (c, n) in enumerate(
            [(1, 2), (1, 10), (1, 10), (1, 10), (8, 16), (8, 16), (1, 2)]
        ):
            sem = asyncio.Semaphore(c)

            async def one(i):
                body = dict(payloads[i % 10])
                body["seed"] = 42 + i
                if rnd == 6:
                    body["prompt"] = [
                        "A red ceramic teapot on a wooden table, soft morning light.",
                        "A small blue sailboat on a quiet lake with green hills in the distance.",
                    ][i]
                async with sem:
                    start = time.perf_counter()
                    async with session.post(
                        url + "/v1/images/generations", json=body
                    ) as response:
                        response.raise_for_status()
                        hdr = time.perf_counter()
                        data = await response.json()
                        end = time.perf_counter()
                    b64 = data["data"][0]["b64_json"]
                    assert b64.startswith("iVBOR")
                    m = data["metrics"]
                    s = next(iter(m["stage_metrics"].values()))
                    row = dict(
                        rnd=rnd,
                        c=c,
                        i=i,
                        e2e=1000 * (end - start),
                        header=1000 * (hdr - start),
                        size=len(b64),
                        stage=s["stage_gen_time_ms"],
                        step=s["denoise_step_latency_ms"],
                        q=s["scheduler_queue_wait_ms"],
                        peak=m["peak_memory_mb"],
                        enc="QwenImage21Pipeline.text_encoder.forward"
                        in m["stage_durations"],
                    )
                    if rnd == 6:
                        image = base64.b64decode(b64)
                        row["sha256"] = hashlib.sha256(image).hexdigest()
                        (output / f"sample-{i}.png").write_bytes(image)
                    return row

            start = time.perf_counter()
            rows = await asyncio.gather(*(one(i) for i in range(n)))
            sec = time.perf_counter() - start
            print(
                "round",
                rnd,
                "c",
                c,
                "n",
                n,
                "sec",
                round(sec, 3),
                "req/s",
                round(n / sec, 5),
                "e2e",
                round(statistics.mean(r["e2e"] for r in rows), 2),
                "step",
                round(statistics.mean(r["step"] for r in rows), 3),
                flush=True,
            )
            print(json.dumps(dict(sec=sec, rows=rows)), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prompts = json.loads(
        Path(__file__).with_name("prompts.json").read_text(encoding="utf-8")
    )
    payloads = [
        dict(
            model=args.model,
            prompt=p,
            n=1,
            response_format="b64_json",
            size="512x512",
            num_inference_steps=20,
            return_stage_metrics=True,
        )
        for p in prompts
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "metrics.jsonl").open("x", encoding="utf-8") as f:
        asyncio.run(run(payloads, args.url.rstrip("/"), f, args.out))
