"""Validate and summarize all native Turbo text-to-image serving records."""

import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
VERSIONS = ("prbase", "prhead", "next13485")
ROUNDS = (
    ("r1", ("prhead", "next13485", "prbase")),
    ("r2", VERSIONS),
    ("r3", ("next13485", "prbase", "prhead")),
)


def read_run(path: Path, concurrency: int) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    expected = 20 if concurrency == 1 else 160
    if not (
        raw["max_concurrency"] == concurrency
        and raw["tokenizer_id"] == "gpt2"
        and raw["endpoint_type"] == "/v1/images/generations"
        and Path(raw["model_id"]).name == "Qwen-Image-2.1-Turbo"
        and raw["request_rate"] == "inf"
        and raw["total_input_tokens"] == expected * 8
        and raw["average_pixels_per_image"] == 1024 * 1024
        and raw["num_prompts"] == raw["completed"] == raw["total_images"] == expected
        and raw["timed_out_requests"]
        == raw["failed"]
        == raw["cancelled_after_timeout_requests"]
        == 0
    ):
        raise ValueError(f"Workload or request count mismatch in {path}")

    e2e = [1000 * value for value in raw["request_latencies_s"]]
    stages = [entry["0"] for entry in raw["request_stage_metrics"]]
    if len(e2e) != expected or len(stages) != expected:
        raise ValueError(f"Incomplete request metrics in {path}")
    if not math.isclose(mean(e2e), raw["mean_e2el_ms"]) or not math.isclose(
        expected / raw["duration"], raw["request_throughput"]
    ):
        raise ValueError(f"Aggregate mismatch in {path}")
    stats = {
        "req_s": raw["request_throughput"],
        "p99_ms": raw["p99_e2el_ms"],
        "mean_peak_memory_mb": raw["mean_peak_memory_mb"],
    }
    for key, values in (
        ("e2e", e2e),
        ("queue", [stage["pipeline_timings"]["queue_wait_ms"] for stage in stages]),
        ("generation", [stage["stage_gen_time_ms"] for stage in stages]),
    ):
        stats[f"{key}_ms"] = mean(values)
        stats[f"{key}_p50_ms"] = median(values)
        stats[f"{key}_max_ms"] = max(values)
    return stats


def summarize(concurrency: int) -> dict:
    relative = "c1/bench.json" if concurrency == 1 else "bench.json"
    pairs = []
    for folder, order in ROUNDS:
        pair = {
            version: read_run(ROOT / folder / version / relative, concurrency)
            for version in order
        }
        pairs.append(pair)
    summary = {}
    for version in VERSIONS:
        summary[version] = {}
        for key in pairs[0][version]:
            values = [pair[version][key] for pair in pairs]
            summary[version][key] = {
                "mean": mean(values),
                "min": min(values),
                "max": max(values),
            }
    deltas = {}
    for reference in VERSIONS[:-1]:
        deltas[reference] = {}
        for key in (
            "e2e_ms",
            "req_s",
            "p99_ms",
            "generation_ms",
            "queue_ms",
            "mean_peak_memory_mb",
        ):
            ratios = [
                100 * (pair["next13485"][key] / pair[reference][key] - 1)
                for pair in pairs
            ]
            base = summary[reference][key]["mean"]
            head = summary["next13485"][key]["mean"]
            deltas[reference][key] = {
                "by_pair_pct": ratios,
                "change_in_means_pct": 100 * (head / base - 1),
            }
    return {"rounds": pairs, "summary": summary, "next13485_vs": deltas}


if __name__ == "__main__":
    print(
        json.dumps({f"C{c}": summarize(c) for c in (1, 8)}, indent=2, allow_nan=False)
    )
