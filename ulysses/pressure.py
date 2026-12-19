import os
from datetime import timedelta
import torch
import torch.distributed as dist
from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import CEOverlapUlysses

rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
MiB = 1024**2
def stats(label):
    free = torch.cuda.mem_get_info()[0]
    unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    print(f"rank={rank} {label} free={free//MiB} MiB cached={unused//MiB} MiB", flush=True)

try:
    print(f"rank={rank} {torch.cuda.get_device_name()} torch={torch.__version__} peer={torch.cuda.can_device_access_peer(rank,1-rank)}",flush=True)
    runner = CEOverlapUlysses(dist.group.WORLD, device=device)
    def configure(seq):
        runner._configure(seq, 56, 128, 7, torch.bfloat16)

    configure(384)
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    stats("warm")
    # Hold live memory without writing it. Leave a reusable 2048 MiB cache
    # block and less driver-free space than the 896 MiB growth request.
    free = torch.cuda.mem_get_info()[0]
    assert free > 6 * 1024 * MiB
    ballast = torch.empty(free - 2560 * MiB, dtype=torch.uint8, device=device)
    cached = torch.empty(2048 * MiB, dtype=torch.uint8, device=device)
    del cached
    torch.cuda.synchronize()
    stats("before")
    assert torch.cuda.mem_get_info()[0] < 896 * MiB
    assert torch.cuda.memory_reserved() - torch.cuda.memory_allocated() >= 2048 * MiB
    try:
        configure(16384)
    except RuntimeError as exc:
        print(f"rank={rank} growth failed: {str(exc)[:450]}",flush=True)
        if "out of memory" not in str(exc).lower() and "out_of_memory" not in str(exc).lower():
            raise
        if os.environ["ARM"] != "base":
            raise
    else:
        stats("grown")
        original = runner.alloc
        # Reuse a smaller shape and retain an unrelated 128 MiB caching block.
        del ballast
        x = torch.empty(128 * MiB, dtype=torch.uint8, device=device)
        del x
        reserved = torch.cuda.memory_reserved()
        configure(512)
        assert runner.alloc is original and torch.cuda.memory_reserved() == reserved
        print(f"rank={rank} growth OK bytes={runner.capacity} reuse OK",flush=True)
        assert os.environ["ARM"] != "base"
finally:
    dist.destroy_process_group()
