import ast
import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer
from vllm_omni.model_extras.hunyuan_image3 import build_ar_stage_inputs

out = Path(sys.argv[1]); model = sys.argv[2]
body = ast.parse((out / "stage_fixed_admission.py").read_text())
constants = {n.targets[0].id: ast.literal_eval(n.value) for n in body.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in {"PROMPTS","HELD_OUT"}}
tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
inputs = {}
for prompt in [*constants["PROMPTS"], constants["HELD_OUT"]]:
    encoded = build_ar_stage_inputs(prompt, tokenizer, None, text_output=True)
    key = hashlib.sha256(json.dumps(tuple(encoded.prompt_token_ids)).encode()).hexdigest()
    inputs[key] = dict(prompt=prompt, input_ids=encoded.prompt_token_ids, formatted_prompt=encoded.prompt)
(out/"inputs.json").write_text(json.dumps(inputs, ensure_ascii=False, indent=2))
for src in sorted((out/"trials").glob("*.json")):
    trial = json.loads(src.read_text())
    if "round_tokens" not in trial:
        continue
    unique = {key:{} for key in inputs}
    for batch in [*trial["round_tokens"],trial["held_out_token_ids"]]:
        for key,ids in batch.items():
            unique[key][tuple(ids)]=tokenizer.decode(ids, skip_special_tokens=False)
    outputs={k:[{"ids":ids,"text":text} for ids,text in variants.items()] for k,variants in unique.items()}
    (out/"outputs").mkdir(exist_ok=True)
    (out/"outputs"/src.name).write_text(json.dumps(outputs,ensure_ascii=False,indent=2))
