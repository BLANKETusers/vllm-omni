# Ulysses overlap workspace timing · vllm-project/vllm-omni#12596

This microbenchmark complements the [memory-pressure probe](../README.md). Both revisions have ample free GPU memory here. The timings cover the real `CEOverlapUlysses._configure` path and a synthetic cache-refill step. No model weights or attention kernels are involved.

## Setup

- Two peer-accessible NVIDIA L20X GPUs in the same reservation. NVIDIA driver 570.133.20, PyTorch 2.14.0+cu130, vLLM 0.35.0, NCCL with two local ranks. The checkouts were imported via PYTHONPATH over older vLLM-Omni 0.34.0.dev0 package metadata.
- Base `6ca06f24c88e05ef55718f2d7407e31c7fbc8f04` and fix `5a0050d7bf27600a1fe5544c665e91dfcdc40bf4`. The later capture-guard change only adds a CPU test.
- Four fresh two-process launches in base / fix / fix / base order. Each has 5 warmup trials (negative trial IDs) and 30 measured trials. Every trial creates a fresh runner, keeping process and communicator startup outside the timer.
- Each rank uses BF16, 56 heads, head dimension 128, 7 chunks. Configure local length 384, grow to 16384, immediately allocate and zero eight simultaneous 256 MiB byte tensors, release them and reconfigure to 512. This isolates a workload that benefits from exactly matching cached blocks. The refill cost depends on the allocator and the next workload.
- Before each first allocation and each growth, clear the allocator cache, allocate eight 256 MiB blocks and free them, outside the timer. `summarize.py` checks that reserved minus allocated bytes match across all four runs by rank, trial and stage. The refill step inherits the actual cache state after growth.
- Before each measurement, both ranks synchronize the device, rendezvous and synchronize again. Time with `perf_counter_ns` through the final device synchronization. Internal workspace synchronization and barriers count. External rendezvous and allocator preparation do not. Each step uses the slower of the two ranks in that trial.
- [Raw measurements](1-base/rank0.csv) are per rank in the four numbered subdirectories. Memory fields use bytes. [Summary](summary.txt) reports milliseconds, median and interpolated p10 and p90, with no outlier removal. The delta is the difference between pooled medians. The probe and analysis were prepared with Codex.

## Reproduce

Use a compatible vLLM-Omni environment with two dedicated, scheduler-allocated GPUs. Set BASE_DIR and FIX_DIR to clean source checkouts at the commits above. Start in this timing directory. The script verifies the loaded class comes from the current checkout.

```bash
set -eo pipefail
here=$PWD
out=$(mktemp -d)
for run in 1-base 2-ulysses 3-ulysses 4-base; do
  case "$run" in
    *-base) repo="$BASE_DIR" ;;
    *-ulysses) repo="$FIX_DIR" ;;
  esac
  (cd "$repo" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:${PYTHONPATH:-}" OMP_NUM_THREADS=4 \
    python -m torch.distributed.run --standalone --nproc-per-node=2 "$here/timing.py" "$out/$run")
done
python summarize.py "$out"
```
