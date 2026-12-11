import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
rows = []
for degree in (1,4):
    baseline = out / f'P{degree}-native'
    for mode in ('K4','K4Graph'):
        candidate = out / f'P{degree}-{mode}'
        if not all((arm/'metrics.json').is_file() for arm in (baseline,candidate)):
            continue
        stats = [json.loads((arm/'metrics.json').read_text()) for arm in (baseline,candidate)]
        row=dict(P=degree, mode=mode, base_mean_s=stats[0]['latency_mean'], candidate_mean_s=stats[1]['latency_mean'], latency_change_pct=100*(stats[1]['latency_mean']/stats[0]['latency_mean']-1),images=[])
        for path in sorted((baseline/'images').glob('*.png')):
            new=candidate/'images'/path.name
            if not new.is_file(): continue
            a,b = (np.asarray(Image.open(x).convert('RGB')).astype(np.float64) for x in (path,new))
            assert a.shape==b.shape==(1024,1024,3)
            d=np.abs(a-b); rms=float(np.sqrt(np.mean(d*d))); psnr=float(20*np.log10(255/rms)) if rms else None
            row['images'].append(dict(name=path.name, exact=bool(not d.any()), mae=float(d.mean()),max_abs=int(d.max()),rmse=rms, psnr_db=psnr,baseline_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256(new.read_bytes()).hexdigest()))
        rows.append(row)
(out/'comparisons.json').write_text(json.dumps(rows,indent=2)+'\n')
repeatability=[]
for folder in sorted(out.glob('P*-*')):
    if not (folder/'raw-requests.json').is_file():
        continue
    samples=json.loads((folder/'raw-requests.json').read_text()); first={}
    for index, row in enumerate(samples):
        key=(row['seed'],row['prompt'])
        image=folder/'images'/f'req_{index:04d}_0.png'
        if key not in first:
            first[key]=image; continue
        if not (image.exists() and first[key].exists()): continue
        a,b=(np.asarray(Image.open(f).convert('RGB')).astype(np.int16) for f in (first[key],image))
        d=np.abs(a-b)
        repeatability.append(dict(arm=folder.name,seed=key[0],first=first[key].name,repeat=image.name,exact=bool(not d.any()),max_abs=int(d.max()),mae=float(d.mean())))
(out/'repeatability.json').write_text(json.dumps(repeatability,indent=2)+'\n')

