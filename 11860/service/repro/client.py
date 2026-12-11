import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'benchmarks' / 'diffusion'))
import diffusion_benchmark_serving as bench

original = bench.calculate_metrics
def with_raw(outputs, total_duration, requests_list, args, slo_enabled):
    rows = []
    for i, (req, out) in enumerate(zip(requests_list, outputs, strict=True)):
        rows.append(dict(request_index=i, prompt=req.prompt, seed=req.seed, width=req.width, height=req.height, steps=req.num_inference_steps, success=out.success, error=out.error, start_perf_counter_s=out.start_time,latency_s=out.latency, peak_memory_mb=out.peak_memory_mb, stage_durations=out.stage_durations))
    Path(os.environ['PR4_RAW_REQUESTS']).write_text(json.dumps(rows,indent=2)+'\n')
    return original(outputs, total_duration, requests_list, args, slo_enabled)
if __name__ == '__main__':
    bench.calculate_metrics = with_raw
    asyncio.run(bench.benchmark(bench.build_parser().parse_args()))
