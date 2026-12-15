from pathlib import Path
import json, hashlib, collections, subprocess, sys
root=Path(__file__).resolve().parent
def read(f): return json.loads((root/f).read_text())
def digest(x): return hashlib.sha256(json.dumps(x, separators=(',',':'),sort_keys=True).encode()).hexdigest()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
subprocess.run([sys.executable,str(root/'compare_results.py')],check=True)
summary=read('summary.json')
src=read('source_check.json')
for nm, key in [('graph.yaml', 'hunyuan_image3_ar_a2_graph.yaml'), ('hunyuan_image3_ar.yaml','hunyuan_image3_ar.yaml')]:
    assert sha(root/nm)==src['files']['vllm_omni/deploy/'+key]
ref=read('A1.json')
x=ref['round_tokens'][0]
y=ref['held_out_token_ids']
rows={}
for k in ['A1','B1','check','B2','A2','A3','B3']:
    r=read(k+'.json')
    assert (root/(k+'.sha')).read_text().strip()==src['sha']
    assert len(r['round_tokens'])==(1 if k=='check' else 5)
    responses=read(k+'.responses.json')
    txt={a['prompt_ids_sha256']:a['text'] for a in responses}
    assert len(responses)==len(txt)==9
    assert {a['prompt_ids_sha256']:a['generated_ids'] for a in responses}==(r['round_tokens'][-1]|r['held_out_token_ids'])
    if k=='A1': tref=txt
    rows[k]=dict(batches=[digest(a) for a in r['round_tokens']],held=digest(r['held_out_token_ids']),returned_text=digest(txt),token_match=all(a==x for a in r['round_tokens']) and r['held_out_token_ids']==y,text_match=txt==tref)
events=root/'check.events'
counts={}
devices=set()
for p in sorted(events.glob('*.driver')):
    driver=p.read_text().splitlines()
    assert driver and set(driver)=={'replay'}
    desc=[line.split('\t') for line in p.with_suffix('.tsv').read_text().splitlines()]
    assert len(driver)==len(desc)==62
    assert len({r[0] for r in desc})==1
    devices.add(desc[0][0])
    sizes=dict(collections.Counter(' '.join(row[1:]) for row in desc))
    assert sizes=={'1 1':31,'2 2':1,'4 4':1,'8 8':29}
    counts[p.stem]=dict(device=desc[0][0],driver_replays=len(driver),manager_calls=len(desc),manager_descriptors=sizes)
assert len(counts)==4 and devices=={'npu:0','npu:1','npu:2','npu:3'}
verdict=dict(order=list(rows),replay_by_worker=counts,token_ids_and_text=rows,all_7_token_exact=all(row['token_match'] for row in rows.values()),all_7_last_batch_and_held_out_text_exact=all(row['text_match'] for row in rows.values()))
(root/'verification.json').write_text(json.dumps(verdict,indent=2)+'\n')
assert verdict['all_7_token_exact'] and verdict['all_7_last_batch_and_held_out_text_exact']
print('Verified recorded checkout digests for the two YAML files, token IDs and returned texts of seven runs and 248 rank-local replays.')
print(rows['A1']['batches'][0],rows['A1']['held'])
