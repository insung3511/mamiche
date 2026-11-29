"""Budgeted model access for the agent ("programmer"). Client side, stdlib only.

The Codex sandbox has no Metal device, so the model runs in forward_server.py
(started outside the sandbox). This client drops a request file into
results/forward_queue/ and waits for the answer. The server enforces the call
budget (forward.budget in config.yaml) and logs every call, so the agent
cannot bypass or reset it.

  python forward.py --prompt "What is 2+2?"                  # base q4
  python forward.py --variant edited --bits 4 --prompts-file p.txt --max-tokens 512
  python forward.py --weights /abs/path/my_edit.safetensors --prompt "..."
  python forward.py --status

--weights: safetensors of replacement tensors, keys in HF naming
(e.g. model.language_model.layers.15.mlp.down_proj.weight). Applied before quantization.
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "results" / "forward_queue"

p = argparse.ArgumentParser()
p.add_argument("--variant", default="base", choices=["base", "edited", "random"])
p.add_argument("--bits", type=int, default=4, help="0 = bf16")
p.add_argument("--weights", help="absolute path to safetensors of replacement tensors")
p.add_argument("--prompt")
p.add_argument("--prompts-file", help="one prompt per line")
p.add_argument("--max-tokens", type=int, default=1024)
p.add_argument("--no-think", action="store_true")
p.add_argument("--status", action="store_true")
p.add_argument("--fidelity", action="store_true",
               help="no generation: mean KL(bf16 base || this model) + top-1 agreement on fixed texts")
p.add_argument("--timeout", type=int, default=3600)
a = p.parse_args()

if a.status:
    req = {"status": True}
elif a.fidelity:
    req = dict(fidelity=True, variant=a.variant, bits=a.bits,
               weights=str(Path(a.weights).resolve()) if a.weights else None)
else:
    prompts = [a.prompt] if a.prompt else [l for l in Path(a.prompts_file).read_text().splitlines() if l.strip()]
    req = dict(prompts=prompts, variant=a.variant, bits=a.bits, max_tokens=a.max_tokens,
               no_think=a.no_think,
               weights=str(Path(a.weights).resolve()) if a.weights else None)

Q.mkdir(parents=True, exist_ok=True)
rid = f"{time.time():.3f}_{uuid.uuid4().hex[:8]}"
tmp = Q / f"{rid}.req.tmp"
tmp.write_text(json.dumps(req))
os.replace(tmp, Q / f"{rid}.req.json")

resp_path = Q / f"{rid}.resp.json"
t0 = time.time()
while not resp_path.exists():
    if time.time() - t0 > a.timeout:
        sys.exit("TIMEOUT: forward_server.py not answering (is it running?)")
    time.sleep(0.3)
resp = json.loads(resp_path.read_text())
resp_path.unlink()
if "error" in resp:
    sys.exit(resp["error"])
if "fidelity" in resp:
    print(json.dumps(resp["fidelity"]))
for item in resp.get("outputs", []):
    print(json.dumps(item, ensure_ascii=False))
print(json.dumps(resp["budget"]), file=sys.stderr)
