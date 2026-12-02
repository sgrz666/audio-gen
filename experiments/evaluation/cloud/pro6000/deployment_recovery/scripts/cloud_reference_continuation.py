"""Continue refs 2/3 only after ref1 proves all frozen cases succeeded."""
import json,subprocess,sys,time
from pathlib import Path
root=Path('/root/autodl-tmp/hh2');env,runner,first=sys.argv[1:4]
folder=root/'evaluation/monday'/first
while True:
 if (folder/'load_failure.txt').exists():raise SystemExit('First reference load failed; no continuation')
 records=folder/'attempts.jsonl'
 if records.exists():
  rows=[json.loads(x) for x in records.read_text().splitlines() if x.strip()]
  if any(x['runtime_status']=='failed' for x in rows):raise SystemExit('First reference failed; no continuation')
  if len(rows)==36:break
  assert len(rows)<36
 time.sleep(15)
for ref in (2,3):
 subprocess.run(['flock',str(root/'logs/gpu.lock'),env,'-u',str(root/'scripts'/runner),str(ref)],cwd=root,check=True)
