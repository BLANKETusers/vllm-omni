import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import requests


def inspect_trace(path):
    read = gzip.open if path.suffix == '.gz' else open
    with read(path, 'rt', encoding='utf-8') as handle:
        events = json.load(handle)['traceEvents']
    scopes={}
    launches=[]
    for event in events:
        if event.get('ph') != 'X': continue
        name=event.get('name','')
        key=(event.get('pid'),event.get('tid'))
        if 'vae_tile_backend.py' in name and re.search(r'\bsubmit\b',name):
            scopes.setdefault(key,[]).append((event['ts'],event['ts']+event.get('dur',0),name))
        elif re.search(r'\b(?:cuda|cu)GraphLaunch(?:_\w+)?\b',name,re.I):
            launches.append((key,event))
    hits=[]
    for key,launch in launches:
        for start,end,scope in scopes.get(key,[]):
            if start <= launch['ts'] <= end:
                hits.append(dict(name=launch['name'],ts=launch['ts'],tid=key[1],pid=key[0],scope=scope))
                break
    with path.open('rb') as f:
        trace_hash=hashlib.file_digest(f,'sha256').hexdigest()
    for hit in hits:
        hit['scope']=hit['scope'][hit['scope'].find('vllm_omni/'):] if 'vllm_omni/' in hit['scope'] else hit['scope']
    return dict(file=path.name, sha256=trace_hash, bytes=path.stat().st_size, total_graph_launches=len(launches), vae_submit_scopes=sum(map(len,scopes.values())),vae_attributed_launches=len(hits), sample=hits[:6])


def profile_one(url, model, prompt, folder):
    traces=folder/'traces'
    request={'model':model,'messages':[{'role':'user','content':prompt}],'extra_body':{'height':1024,'width':1024,'num_inference_steps':1,'seed':34}}
    (folder/'diagnostic-request.json').write_text(json.dumps(request,indent=2)+'\n')
    def generate():
        response=requests.post(url+'/v1/chat/completions',json=request,timeout=600)
        response.raise_for_status()
        content=response.json()['choices'][0]['message']['content']
        images=[c['image_url']['url'] for c in content if c.get('type')=='image_url']
        assert len(images)==1
        return hashlib.sha256(base64.b64decode(images[0].split(',',1)[1],validate=True)).hexdigest()
    warmup=generate()
    control={'stages':[0]}
    start=requests.post(url+'/start_profile',json=control,timeout=240)
    (folder/'profile-start.json').write_text(start.text)
    start.raise_for_status()
    try: measured=generate()
    finally:
        stop=requests.post(url+'/stop_profile',json=control,timeout=600)
        (folder/'profile-stop.json').write_text(stop.text)
        stop.raise_for_status()
    # stop_profile can return while the worker's gzip subprocess is still writing.
    end=time.monotonic()+300
    while True:
        gz=sorted(traces.rglob('trace_rank*.json.gz'))
        raw=sorted(traces.rglob('trace_rank*.json'))
        if len(gz)>=4 and not raw or time.monotonic()>=end:
            break
        time.sleep(1)
    files=[p for p in gz if not p.with_suffix('').exists()]+raw
    records=[inspect_trace(path) for path in files]
    result=dict(source='separate service instance after timed arms; torch profiler enabled only around second request', warmup_sha256=warmup,observed_sha256=measured, per_trace=records, vae_submit_graph_launches=sum(r['vae_attributed_launches'] for r in records))
    (folder/'attribution.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
