import json,statistics
from pathlib import Path
w=Path(__file__).resolve().parent
keys=['A1','B1','B2','A2','A3','B3']
tag={'A':'6d47eb1d3e69642a82a94b570d7b4b03bdf76271','B':'6d47eb1d3e69642a82a94b570d7b4b03bdf76271'}
runs={}
for k in keys:
    s=(w/(k+'.sha')).read_text().strip()
    assert s==tag[k[0]]
    data=json.loads((w/(k+'.json')).read_text())
    records=json.loads((w/(k+'.responses.json')).read_text())
    chunks=data['round_tokens']
    held=data['held_out_token_ids']
    assert len(chunks)==5 and len(held)==1 and len(data['samples'])==3
    assert all(len(a)==8 and all(len(b)==32 for b in a.values()) for a in chunks)
    assert all(len(b)==32 for b in held.values())
    assert not (set(chunks[-1])&set(held))
    returned={x['prompt_ids_sha256']:x['generated_ids'] for x in records}
    texts={x['prompt_ids_sha256']:x['text'] for x in records}
    assert len(returned)==len(texts)==9 and returned==(chunks[-1] | held)
    assert all(isinstance(x,str) for x in texts.values())
    if k=='A1':ref=chunks[0];refheld=held;reftext=texts
    tps=statistics.median(data['samples'])
    assert tps==data['output_tps']
    runs[k]=dict(revision=s,throughput=tps,samples=data['samples'],matches=[sum(x.get(h)==ids for h,ids in ref.items()) for x in chunks],held_exact=refheld==held,returned_text_exact=texts==reftext)
a,b=([runs[k+str(i)]['throughput'] for i in range(1,4)] for k in 'AB')
delta=lambda x,y:100*(y/x-1)
deltas=[delta(x,y) for x,y in zip(a,b)]
med=statistics.median
gain=delta(med(a),med(b))
spread=100*(max(a)-min(a))/med(a)
exact=all(r['matches']==[8]*5 and r['held_exact'] for r in runs.values())
summary=dict(runs=runs,base_median=med(a),candidate_median=med(b),paired_changes_pct=deltas,paired_median_pct=med(deltas),gain_pct=gain,spread_pct=spread,token_exact=exact,qualified=bool(exact and min(deltas)>0 and gain>max(1.0,spread)))
(w/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
del summary['runs']
print(json.dumps(summary,indent=2))
