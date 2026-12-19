"""Two dedicated, peer-accessible devices. Run with torchrun --standalone --nproc-per-node=2 timing.py OUT_DIR."""
import csv
import gc
import inspect
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEOverlapUlysses

MIB = 1024**2
WARMUP = 5
MEASURED = 30
RANK = int(os.environ["LOCAL_RANK"])
DEVICE = torch.device("cuda", RANK)
REV = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert Path(inspect.getfile(CEOverlapUlysses)).resolve().is_relative_to(Path.cwd().resolve())
assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"])


def boundary():
    torch.cuda.synchronize(DEVICE)
    dist.barrier(device_ids=[RANK])
    torch.cuda.synchronize(DEVICE)


def idle_bytes():
    return torch.cuda.memory_reserved(DEVICE) - torch.cuda.memory_allocated(DEVICE)


def blocks():
    return [torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE) for _ in range(8)]


def prime():
    boundary()
    torch.cuda.empty_cache()
    tmp = blocks()
    del tmp
    torch.cuda.synchronize(DEVICE)
    assert idle_bytes() >= 2048 * MIB


def refill():
    tmp = blocks()
    for t in tmp:
        t.zero_()
    return tmp


def measure(row, stage, fn):
    boundary()
    row[stage + "_idle_before"] = idle_bytes()
    row[stage + "_free_before"] = torch.cuda.mem_get_info(DEVICE)[0]
    boundary()
    t0 = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize(DEVICE)
    row[stage + "_ns"] = time.perf_counter_ns() - t0
    row[stage + "_idle_after"] = idle_bytes()
    return result


def trial(i):
    row = dict(rev=REV, rank=RANK, trial=i, gpu=torch.cuda.get_device_name(DEVICE), torch=torch.__version__)
    runner = CEOverlapUlysses(dist.group.WORLD, device=DEVICE)

    def configure(n):
        runner._configure(n, 56, 128, 7, torch.bfloat16)

    prime()
    measure(row, "first", lambda: configure(384))
    assert runner.capacity < 896 * MIB
    prime()
    measure(row, "grow", lambda: configure(16384))
    assert runner.capacity == 939528192
    tmp = measure(row, "refill", refill)
    del tmp
    allocation = runner.alloc
    measure(row, "reuse", lambda: configure(512))
    assert runner.alloc is allocation
    assert row["reuse_idle_after"] == row["reuse_idle_before"]
    boundary()
    return row


def main():
    torch.cuda.set_device(DEVICE)
    dist.init_process_group("nccl", device_id=DEVICE, timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() == 2
        assert torch.cuda.can_device_access_peer(RANK, 1 - RANK)
        assert torch.cuda.mem_get_info(DEVICE)[0] > 8 * 1024 * MIB
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"rank{RANK}.csv").open("x", newline="") as f:
            for i in range(-WARMUP, MEASURED):
                gc.collect()
                row = trial(i)
                if i == -WARMUP:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
        print(f"completed {REV} rank={RANK} trials={MEASURED}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
