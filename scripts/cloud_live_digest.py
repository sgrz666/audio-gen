"""Read-only live digest; generated is runtime success, not quality acceptance."""
import json,subprocess,datetime
from pathlib import Path
root=Path('/root/autodl-tmp/hh2');runs={}
for p in sorted((root/'evaluation/monday').glob('*/attempts.jsonl')):
 if not any(x in p.parent.name for x in ['index25','moss4','moss8','m5_clone','firered','zonos','qwen17_base']):continue
 rows=[]
 for line in p.read_text().splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:pass
 runs[p.parent.name]={'generated':sum(x.get('runtime_status')=='generated' for x in rows),'failed':sum(x.get('runtime_status')=='failed' for x in rows),'protocol_invalid':(p.parent/'protocol_invalid.json').exists(),'last_write_utc':datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat()}
ps=subprocess.check_output(['ps','-eo','pid,etime,pcpu,stat,args'],text=True)
active=[x for x in ps.splitlines() if 'python -u ' in x and 'run_cloud' in x and 'flock' not in x and 'bash -c' not in x]
print(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader'],text=True).strip(),'active':active,'runs':runs},ensure_ascii=False,indent=2))
