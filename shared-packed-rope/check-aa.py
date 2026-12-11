import json
import sys
from pathlib import Path

results = [json.loads(Path(name).read_text()) for name in sys.argv[1:]]
reference = results[0]["round_tokens"][0]
for result in results:
    exact = [sum(ids == reference.get(key) for key, ids in step.items()) for step in result["round_tokens"]]
    print("exact prompts per batch", exact, flush=True)
    if exact != [8] * 5 or result["held_out_token_ids"] != results[0]["held_out_token_ids"]:
        sys.exit(1)
