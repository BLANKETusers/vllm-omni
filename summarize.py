from pathlib import Path
import json, hashlib, statistics
from PIL import Image
import numpy as np

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

runs=rows('perf/step/observations.jsonl')
for mode in ['native','auto','autog']:
    part=[r for r in runs if r['mode']==mode]
    t=np.array([v for r in part for v in r['timing_ms']])
    print(mode,'median ms',np.median(t,0),'peak reserved MiB',max(r['peak_reserved_mib'] for r in part),'max abs',np.max([r['max_abs'] for r in part],0))
p=Path('e2e/paired2')
for mode in ['native','autog']:
    data=rows(p/mode/'raw.jsonl')
    for r in data:
        img=p/mode/(r['request_id']+'.png')
        assert hashlib.sha256(img.read_bytes()).hexdigest()==r['sha256']
        if r['kind']=='edit':
            assert hashlib.sha256((p/'conditioning.png').read_bytes()).hexdigest()==r['input_sha256']
    for kind in ['generate','edit']:
        selected=[r for r in data if r['kind']==kind and not r['warm']]
        print(mode,kind,'median ms',statistics.median(r['e2e_ms'] for r in selected),'peak MB',max(r['metrics']['peak_memory_mb'] for r in selected))
for f in sorted((p/'native').glob('test*.png')):
    a,b=[np.asarray(Image.open(p/m/f.name).convert('RGB'),dtype=float) for m in ['native','autog']]
    assert a.shape==b.shape==(1024,1024,3)
    delta=np.abs(a-b)
    print(f.name,'MAE',round(delta.mean(),4),'max',delta.max(),'PSNR dB',round(10*np.log10(255**2/(delta**2).mean()),2) if delta.max() else 'identical')
