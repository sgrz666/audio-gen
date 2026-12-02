"""Compact read-only status for the running cloud evaluation."""
import fnmatch
import json
from pathlib import Path
import shutil
import subprocess
import datetime

root=Path('/root/autodl-tmp/hh2')
shared=Path('/root/autodl-fs/hh2')
status={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip(),
        'free_GB':{str(p):round(shutil.disk_usage(p).free/1e9,1) for p in [Path('/'),root,shared]},
        'runs':{},'models':{}}
for p in (root/'evaluation/monday').glob('*/attempts.jsonl'):
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    status['runs'][p.parent.name]={'attempted':len(rows),'generated':sum(x.get('runtime_status')=='generated' for x in rows),'failed':sum(x.get('runtime_status')=='failed' for x in rows)}
    status['runs'][p.parent.name]['protocol_invalid']=(p.parent/'protocol_invalid.json').exists()
for p in (shared/'models').glob('*/hh2_source.json'):
    source=json.loads(p.read_text())
    expected=sum(x['size'] or 0 for x in source['files'] if not any(fnmatch.fnmatch(x['file'],pattern) for pattern in ['*.mp3','*.wav','*.mp4','*.gguf','*.png','*.jpg']))
    downloaded=sum(x.stat().st_size for x in p.parent.rglob('*') if x.is_file())
    status['models'][source['repo']]={'expected_GB':round(expected/1e9,2),'present_GB':round(downloaded/1e9,2),'verified':(p.parent/'hh2_verified.json').exists()}
print(json.dumps(status,ensure_ascii=False,indent=2))
