import json
from pathlib import Path
import sys
import numpy as np

baseline, candidate = map(Path, sys.argv[1:])
out = {"baseline": baseline.name, "candidate": candidate.name, "rtol": 1e-3, "atol": 1e-3, "outputs": {}}
files = sorted(baseline.glob("*.npy"))
matched = sorted(candidate.glob("*.npy"))
assert {p.name for p in files} == {p.name for p in matched} and len(files) == 8
for f in files:
    a, b = np.load(f), np.load(candidate / f.name)
    np.testing.assert_allclose(b, a, rtol=out["rtol"], atol=out["atol"])
    out["outputs"][f.name] = {"shape": list(a.shape), "max_abs": float(np.max(np.abs(a - b))),
                              "bitwise_equal": bool(np.array_equal(a, b))}
print(json.dumps(out, indent=2))
(candidate / "versus-original.json").write_text(json.dumps(out, indent=2) + "\n")
