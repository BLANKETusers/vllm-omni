"""Compare whole-stage outputs and warmed throughput for the recorded arms."""
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
trials = {p.stem: json.loads(p.read_text()) for p in (root / "trials").glob("*.json")}
reference = trials["stock1"]["round_tokens"][0]
held_reference = trials["stock1"]["held_out_token_ids"]
assert len(reference) == 8 and len(held_reference) == 1 and not reference.keys() & held_reference.keys()
assert all(len(ids) == 32 for ids in [*reference.values(), *held_reference.values()])

response_files = sorted((root / "responses").glob("*.responses.json"))
text_reference = None
if response_files:
    first = json.loads(response_files[0].read_text())
    text_reference = {rec["prompt_ids_sha256"]:rec["text"] for rec in first}
    assert len(text_reference)==9 and all(isinstance(t,str) for t in text_reference.values())

outputs = {}
for run,trial in sorted(trials.items()):
    assert len(trial["round_tokens"]) == 5 and len(trial["samples"]) == 3
    counts = [sum(tokens == reference.get(key) for key,tokens in batch.items()) for batch in trial["round_tokens"]]
    held_exact = trial["held_out_token_ids"] == held_reference
    response_file = root / "responses" / f"{run}.responses.json"
    response_matches = None
    response_text_exact = None
    if response_file.exists():
        records = json.loads(response_file.read_text())
        assert len(records) == 9
        observed = {rec["prompt_ids_sha256"]:rec["generated_ids"] for rec in records}
        response_matches = observed == trial["round_tokens"][-1] | trial["held_out_token_ids"]
        response_text_exact = {rec["prompt_ids_sha256"]:rec["text"] for rec in records} == text_reference
    outputs[run] = dict(sha=(root / "trials" / f"{run}.sha").read_text().strip(),
                        devices=(root / "trials" / f"{run}.devices").read_text().strip(),
                        median_tps=trial["output_tps"], timed_tps=trial["samples"],
                        exact_prompts_per_batch=counts, held_exact=held_exact,
                        actual_text_and_final_token_payload_recorded=response_file.exists(),
                        actual_response_ids_match=response_matches,actual_returned_text_exact=response_text_exact,
                        exact=counts == [8]*5 and all(len(b)==8 for b in trial["round_tokens"]) and held_exact and response_matches is not False and response_text_exact is not False)
exact = all(x["exact"] for x in outputs.values())
comparisons = {}
for name,lhs,rhs in [("shared_vs_stock","base","shared"),("packed_vs_shared","shared","packed"),("packed_vs_stock","base","packed")]:
    pairs=[]
    for i in [1,2,3]:
        a,b = f"{lhs}{i}", f"{rhs}{i}"
        if a in outputs and b in outputs:
            av,bv = outputs[a]["median_tps"],outputs[b]["median_tps"]
            pairs.append(dict(pair=i,baseline=a,candidate=b,baseline_tps=av,candidate_tps=bv,percent=100*(bv/av-1),exact=outputs[a]["exact"] and outputs[b]["exact"]))
    if pairs:
        a = statistics.median(x["baseline_tps"] for x in pairs)
        b = statistics.median(x["candidate_tps"] for x in pairs)
        spread = 100 * (max(x["baseline_tps"] for x in pairs) - min(x["baseline_tps"] for x in pairs)) / a
        gain = 100 * (b/a-1)
        gate = max(1.0, spread)
        qualified = (all(x["exact"] and x["percent"] > 0 for x in pairs) and gain > gate) if len(pairs) == 3 else None
        comparisons[name]=dict(pairs=pairs,median_baseline_tps=a,median_candidate_tps=b,ratio_of_medians_percent=gain,median_paired_percent=statistics.median(x["percent"] for x in pairs),baseline_peak_to_peak_percent=spread,minimum_gain_percent=gate,qualified=qualified)
summary = dict(reference="stock1",actual_text_reference=response_files[0].name if response_files else None,pair_order=[["base1","shared1","packed1"],["packed2","shared2","base2"],["base3","shared3","packed3"]],all_recorded_outputs_exact=exact,trials=outputs,comparisons=comparisons)
(root/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps({"all_recorded_outputs_exact":exact,"comparisons":comparisons},indent=2))
