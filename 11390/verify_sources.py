import importlib.util, os, sys, subprocess, json, hashlib, re
from pathlib import Path
from importlib.machinery import PathFinder
src=Path(os.environ['OMNI_REPO']).resolve()
head=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'], text=True).strip()
assert head==Path("candidate.sha").read_text().strip()
files={}
for dotted in ['vllm_omni','vllm_omni.version','vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3','vllm_omni.worker_v2.omni_model_runner','vllm_omni.engine.stage_init_utils','vllm_omni.config.omni_config','vllm_omni.config.stage_config','vllm_omni.model_executor.models.hunyuan_image3._hunyuan_v1_vendored']:
    search=None
    for i,name in enumerate(dotted.split('.')):
        spec=PathFinder.find_spec('.'.join(dotted.split('.')[:i+1]),search)
        assert spec is not None, (dotted,name)
        search=spec.submodule_search_locations
    file=Path(spec.origin).resolve()
    rel=str(file.relative_to(src))
    data=file.read_bytes()
    assert data==subprocess.check_output(['git','-C',str(src),'show',head+':'+rel])
    files[rel]=hashlib.sha256(data).hexdigest()
for file in ('hunyuan_image3_ar.yaml','hunyuan_image3_ar_a2_graph.yaml'):
    rel='vllm_omni/deploy/'+file
    data=(src/rel).read_bytes()
    assert data==subprocess.check_output(['git','-C',str(src),'show',head+':'+rel])
    files[rel]=hashlib.sha256(data).hexdigest()
version=None
for finder in sys.meta_path:
    spec=finder.find_spec('vllm_omni._version',[str(src/'vllm_omni')])
    if spec:
        m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        version=dict(label=m.__version__,from_checkout=Path(spec.origin).is_relative_to(src),loader=finder.__name__)
        break
runtime={}
for name in ['vllm','vllm_ascend','torch','torch_npu']:
    origin=Path(importlib.util.find_spec(name).origin)
    assert 'image35' in origin.parts
    p=origin.parent/'version.py'
    if not p.exists():p=origin.parent/'_version.py'
    if p.exists():
        runtime[name]=[s[:109] for s in p.read_text().splitlines() if s.startswith(('__version__ =','version =','git_version =','__version__:'))][:3]
data=dict(sha=head,files=files,version_module=version,runtime=runtime,python=sys.version.split()[0])
print(json.dumps(data,indent=2))
