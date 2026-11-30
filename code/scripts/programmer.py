"""Minimal driver for the frontier "programmer" (Astra) via `codex exec`.

Keeps the harness as thin and fixed as possible:
  - user config, rules, hooks, plugins and AGENTS.md are switched off
  - the agent works only in runs/<name>/workspace (workspace-write sandbox)
  - the model touches Qwen only through scripts/forward.py (call budget)
  - every call's tokens are appended to programmer.per_call_log, and a call is
    refused once the logged total reaches programmer.total_token_budget

  python programmer.py --name smoke --prompt "Reply with exactly: ASTRA_OK"
  python programmer.py --name expA_s0 --prompt-file prompts/expA.md
  python programmer.py --status
"""
import argparse
import json
import subprocess
import sys
import time

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
P = CFG["programmer"]
LOG = ROOT / P["per_call_log"]


def total_used():
    if not LOG.exists():
        return 0
    return sum(json.loads(l)["total_tokens"] for l in LOG.read_text().splitlines() if l.strip())


def find_usage(events):
    """Sum token usage over all usage-bearing events (field names vary by version)."""
    keys = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
    tot = dict.fromkeys(keys, 0)

    def walk(o):
        if isinstance(o, dict):
            if "usage" in o and isinstance(o["usage"], dict):
                for k in keys:
                    tot[k] += int(o["usage"].get(k, 0) or 0)
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for e in events:
        walk(e)
    return tot


p = argparse.ArgumentParser()
p.add_argument("--name")
p.add_argument("--prompt")
p.add_argument("--prompt-file")
p.add_argument("--timeout", type=int, default=6 * 3600)
p.add_argument("--status", action="store_true")
p.add_argument("--harness", default="minimal", choices=["minimal", "default"],
               help="minimal: user config/hooks/plugins/AGENTS.md off; default: user Codex setup")
p.add_argument("--resume", help="Codex session id to resume (e.g. after a usage-limit stop); --name = same run")
p.add_argument("--dry-run", action="store_true", help="print the codex command only")
a = p.parse_args()

if a.status:
    print(json.dumps({"used": total_used(), "budget": P["total_token_budget"],
                      "remaining": P["total_token_budget"] - total_used()}))
    sys.exit(0)

prompt = a.prompt if a.prompt else Path(a.prompt_file).read_text()
run_dir = ROOT / "runs" / a.name
ws = run_dir / "workspace"
ws.mkdir(parents=True, exist_ok=True)
prompt = (f"Your workspace is {ws} ; write files only there. Access the Qwen model only via "
          f"{ROOT}/.venv/bin/python {ROOT}/scripts/forward.py (call budget enforced).\n\n" + prompt)
tag = f"resume{int(time.time())}_" if a.resume else ""
(run_dir / f"{tag}prompt.md").write_text(prompt)

if total_used() + P["overhead_tokens_per_call"] > P["total_token_budget"]:
    sys.exit(f"REFUSED: token budget {P['total_token_budget']}, used {total_used()}")

MINIMAL = ["--ignore-user-config", "--ignore-rules",
           "--disable", "hooks", "--disable", "plugins", "--disable", "memories",
           "-c", "project_doc_max_bytes=0"]
RESUME = ["resume"] if a.resume else []
SANDBOX = (["-c", 'sandbox_mode="workspace-write"'] if a.resume  # `exec resume` has no -s/-C flags
           else ["-s", "workspace-write", "-C", str(ROOT)])
cmd = ["codex", "exec", *RESUME, "--skip-git-repo-check",
       *([x for x in MINIMAL if x != "--ignore-rules"] if a.resume and a.harness == "minimal"
         else MINIMAL if a.harness == "minimal" else []),
       "-c", f'model_reasoning_effort="{P["reasoning_effort"]}"',
       "-m", P["model"], *SANDBOX, *([a.resume] if a.resume else []),
       # -C must be the project root: in a fresh runs/<name>/workspace dir Astra made no tool
       # calls at all (2026-11-29). The agent is told to write only inside its workspace.
       prompt]  # plain-text output: with --json, Astra's tool calls did not run (2026-11-29)
if a.dry_run:
    print(" ".join(cmd))
    sys.exit(0)

def fwd_used():
    log = ROOT / CFG["forward"]["log"]
    return sum(json.loads(l)["n"] for l in log.read_text().splitlines() if l.strip()) if log.exists() else 0


chk = subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/forward.py"), "--status",
                      "--timeout", "900"], capture_output=True, text=True)
if chk.returncode != 0:
    sys.exit("forward_server.py is not running: start it outside the sandbox first")
fwd0 = fwd_used()
t0 = time.time()
proc = subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=a.timeout)
secs = time.time() - t0
(run_dir / f"{tag}stdout.txt").write_text(proc.stdout)
(run_dir / f"{tag}stderr.txt").write_text(proc.stderr)

out = proc.stdout + "\n" + proc.stderr
lines = out.splitlines()
tool_calls = sum(1 for l in lines if l.strip() == "exec" or l.startswith("hook: PreToolUse") and "Completed" not in l)
total = 0
for i, l in enumerate(lines):
    if l.strip() == "tokens used" and i + 1 < len(lines):
        total = int(lines[i + 1].strip().replace(",", "") or 0)
last = [i for i, l in enumerate(lines) if l.strip() == "codex"]
end = next((i for i, l in enumerate(lines) if l.strip() == "tokens used"), len(lines))
final = "\n".join(l for l in lines[last[-1] + 1:end] if not l.startswith("hook:")) if last else ""
(run_dir / f"{tag}last_message.md").write_text(final)
models = sorted({l.split(":", 1)[1].strip() for l in lines if l.startswith("model:")})
u = {}
rec = dict(t=time.time(), name=a.name + ("+" + tag.rstrip("_") if tag else ""), harness=a.harness,
           tool_calls=tool_calls, forward_calls=fwd_used() - fwd0, model_requested=P["model"], models_seen=models,
           exit=proc.returncode, seconds=round(secs), total_tokens=total, **u)
LOG.parent.mkdir(parents=True, exist_ok=True)
with open(LOG, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
if total > P["max_tokens_per_call"]:
    print(f"WARNING: call used {total} tokens (> max_tokens_per_call)", file=sys.stderr)
print(f"total used {total_used()} / {P['total_token_budget']}", file=sys.stderr)
