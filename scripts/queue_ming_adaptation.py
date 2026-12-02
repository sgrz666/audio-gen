import subprocess,time,json
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');base=Path('/root/autodl-fs/hh2/results/experimental_adaptation/ming05');deadline=time.time()+10800
while not (base/'cluster_0/report.json').exists():
 if time.time()>deadline:raise TimeoutError('Ming cluster 0 did not finish')
 time.sleep(15)
for c in ['1','2']:
 if (base/f'cluster_{c}/report.json').exists():continue
 with (R/f'logs/train_experimental_ming_{c}.log').open('w') as log:
  result=subprocess.run([str(R/'env-ming/bin/python'),'-u',str(R/'scripts/train_experimental_ming.py'),c],stdout=log,stderr=subprocess.STDOUT,timeout=10800)
 print('DONE',c,result.returncode,flush=True)
