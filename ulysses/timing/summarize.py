"""Summarize the four runs in a timing directory. Use Python 3.10+."""
import csv
from collections import defaultdict
from pathlib import Path
import statistics as stats
import sys

root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
stages = ("first", "grow", "refill", "reuse")
runs = ("1-base", "2-ulysses", "3-ulysses", "4-base")
revisions = {"base": "6ca06f24c88e05ef55718f2d7407e31c7fbc8f04", "ulysses": "5a0050d7bf27600a1fe5544c665e91dfcdc40bf4"}
pooled = defaultdict(list)
idle = {}
free = []
after = defaultdict(list)

def summary(times):
    q = stats.quantiles(times, n=10, method="inclusive")
    return f"{stats.median(times):.3f} [{q[0]:.3f}, {q[-1]:.3f}]"

for run in runs:
    arm = run.split("-")[1]
    observations = []
    for rank in range(2):
        with (root / run / f"rank{rank}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["trial"]) for r in rows] == list(range(-5, 30))
        assert all(int(r["rank"]) == rank and r["rev"] == revisions[arm] for r in rows)
        for r in rows:
            for s in ("first", "grow"):
                key = (rank, int(r["trial"]), s)
                size = int(r[s + "_idle_before"])
                assert size >= 2048 * 2**20
                assert idle.setdefault(key, size) == size, (key, run, size, idle[key])
                free.append(int(r[s + "_free_before"]))
            assert r["grow_idle_after"] == r["refill_idle_before"]
            assert r["reuse_idle_before"] == r["reuse_idle_after"]
            if int(r["trial"]) >= 0:
                after[arm].append(int(r["grow_idle_after"]))
        observations.append(rows[5:])
    print(run)
    for s in stages:
        times = [max(int(a[s + "_ns"]), int(b[s + "_ns"])) / 1e6 for a, b in zip(*observations, strict=True)]
        print("  ", s, summary(times))
        pooled[arm, s].extend(times)

print("Before first/grow: matching idle bytes by stage, rank and trial across all runs.",
      "Range (MiB):", min(idle.values()) / 2**20, max(idle.values()) / 2**20)
print("Minimum driver free before first or growth (GiB):", min(free) / 2**30)
for arm in revisions:
    print(arm, "idle after growth in MiB:", min(after[arm]) / 2**20, max(after[arm]) / 2**20)
print("60 measured trials per revision, max across ranks per step, ms, median [p10, p90]")
for s in stages:
    a, b = pooled["base", s], pooled["ulysses", s]
    assert len(a) == len(b) == 60
    print(s, summary(a), summary(b), "difference of medians", f"{stats.median(b) - stats.median(a):+.3f}")
