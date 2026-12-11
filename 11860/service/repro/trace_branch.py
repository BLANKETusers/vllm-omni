import gzip,hashlib,json,re,sys
from pathlib import Path
def main(folder):
    records=[]
    for path in sorted((folder/'traces').rglob('trace_rank*.json.gz')):
        with gzip.open(path,'rt',encoding='utf-8') as f:events=json.load(f)['traceEvents']
        scopes={}
        calls=[]
        for x in events:
            if x.get('ph')!='X':continue
            name=x.get('name','')
            if 'vae_tile_backend.py' in name and re.search(r'\bsubmit\b',name):
                key=(x['pid'],x['tid'])
                scopes.setdefault(key,[]).append(dict(start=x['ts'],end=x['ts']+x['dur'],direct_decode_calls=0,conv3d_cpu_ops=0,graph_launches=0))
            elif 'vae_tile_runner.py' in name and re.search(r'\b_decode_tensor\b',name): calls.append((x,'direct_decode_calls'))
            elif name=='aten::conv3d':calls.append((x,'conv3d_cpu_ops'))
            elif re.search(r'\b(?:cu|cuda)GraphLaunch(?:_\w+)?\b',name,re.I):calls.append((x,'graph_launches'))
        for x,field in calls:
            for scope in scopes.get((x['pid'],x['tid']),[]):
                if scope['start']<=x['ts']<=scope['end']:scope[field]+=1;break
        with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        records.append(dict(rank_file=path.name,sha256=sha,submit_scopes=[scope for group in scopes.values() for scope in group]))
    (folder/'fallback-evidence.json').write_text(json.dumps({'method':'Match submission intervals to the Python _decode_tensor callback, aten::conv3d CPU scope, and native graph API on the same process/thread in an out-of-band profiled request. A _decode_tensor call enclosed by live CudaVaeTileBackend.submit is its explicit eager branch. Capturing itself happens before the request.','per_rank':records},indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
