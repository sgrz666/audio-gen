import subprocess,time,json,sys,datetime,shutil
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');B=Path('/root/autodl-fs/hh2/results/experimental_adaptation');model=sys.argv[1];assert model in ['qwen','audio8'];env='env-qwen' if model=='qwen' else 'env-audio8'
while not all((B/m/'cluster_2/report.json').exists() for m in ['voxcpm2','ming05']):time.sleep(20)
for c in ['0','1','2']:
 if datetime.datetime.now()>datetime.datetime(2026,11,14,9,30):
  (R/f'logs/deferred_training_{model}_{c}.json').write_text(json.dumps({'reason':'deadline protection; do not start long training before backup cutoff','cluster':c}));continue
 free=shutil.disk_usage('/root/autodl-fs').free
 if free<9*1024**3:
  print('WAIT_DISK',free,flush=True)
  while shutil.disk_usage('/root/autodl-fs').free<9*1024**3:
   if datetime.datetime.now()>datetime.datetime(2026,11,14,9,30):raise RuntimeError('disk pressure persists; deferred')
   time.sleep(30)
 with (R/f'logs/train_experimental_{model}_{c}.log').open('a') as log:
  result=subprocess.run([str(R/env/'bin/python'),'-u',str(R/f'scripts/train_experimental_{model}.py'),c],stdout=log,stderr=subprocess.STDOUT,timeout=10800)
 print('TRAIN_EXIT',model,c,result.returncode,flush=True)
 if result.returncode:break
