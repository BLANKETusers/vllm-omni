from pathlib import Path
import hashlib, json, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image
d=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def img(p):
    im=Image.open(p)
    assert im.size==(512,512)
    return np.asarray(im.convert("RGB"),dtype=np.int32)
digests=set()
count=0
for name in ['upstream-default','upstream-repeat','candidate-opt-in','candidate-default']:
    arm=d/name
    digests.add(read(arm/'adapter.json')['sha256'])
    hashes=read(arm/'checksums.json')
    assert hashes=={p.name:sha(p) for p in arm.glob('*.png')}
    count+=len(hashes)
    env=read(arm/'environment.json')
    assert env['sha']==('77c2e63ac74b51e1833bffdf55c90404be8437ac' if name.startswith('candidate') else '2e5f76165c4239f02e345430e63ccf2dfa2e52a1')
    image={k[:-4]:img(arm/k) for k in hashes}
    assert np.array_equal(image['baseline'],image['restored'])
    if name=='candidate-default':
        assert set(image)=={'baseline','restored'} and '--enable-moe-lora' in (arm/'rejection.txt').read_text()
    else:
        assert np.array_equal(image['baseline'],image['zero_scale'])
        assert np.array_equal(image['adapted'],image['repeated'])
        assert np.abs(image['baseline']-image['adapted']).mean()>0.1
assert count==17 and len(digests)==1
original=read(d/'comparisons.json')
assert len(original)==25
with tempfile.TemporaryDirectory() as t:
    for p in d.glob('*/*.png'):
        dst=Path(t)/p.parent.name
        dst.mkdir(exist_ok=True)
        shutil.copyfile(p,dst/p.name)
    subprocess.run([sys.executable,str(d/'repro/compare.py'),t],check=True,stdout=subprocess.DEVNULL)
    assert read(Path(t)/'comparisons.json')==original
print('Verified 17 PNGs, four SHA bindings, one shared adapter digest, lifecycle invariants and all 25 RGB differences.')
