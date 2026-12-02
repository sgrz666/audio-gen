import json,subprocess
from pathlib import Path
r=subprocess.run(['ssh','-i','C:/Users/dragoncat/.ssh/autodl_hh2_rsa','-p','51616','root@gpu-host.example.invalid','cd /root/autodl-tmp/hh2 && /root/miniconda3/bin/python scripts/cloud_status.py'],capture_output=True,text=True,encoding='utf-8',check=True)
d=json.loads(r.stdout);Path('evaluation/cloud/pro6000/live_status_20261113_1715.json').write_text(r.stdout,encoding='utf-8');print(json.dumps({k:v for k,v in d['runs'].items() if any(x in k for x in ['index25','moss4','moss8','m5_clone','firered'])},ensure_ascii=False))
