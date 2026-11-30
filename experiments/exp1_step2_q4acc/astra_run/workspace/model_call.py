"""Log all budgeted access through the sole authorized model client."""
import subprocess, sys, json, datetime
from pathlib import Path
root=Path(__file__).resolve().parent
cmd=['/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python','/Users/bahk_insung/Documents/wsp-edge/scripts/forward.py',*sys.argv[1:]]
result=subprocess.run(cmd,text=True,capture_output=True,cwd=root)
entry=dict(time=datetime.datetime.now().isoformat(),args=sys.argv[1:],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
with (root/'calls.jsonl').open('a') as f: f.write(json.dumps(entry)+'\n')
print(result.stdout,end=''); print(result.stderr,end='',file=sys.stderr)
sys.exit(result.returncode)
