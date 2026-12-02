import subprocess,time,json,sys,datetime
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');model=sys.argv[1];env={'voxcpm2':'env-vox','ming05':'env-ming','qwen17':'env-qwen','audio8':'env-audio8'}[model];base=Path('/root/autodl-fs/hh2/results/experimental_adaptation')/model
for c in ['0','1','2']:
 while not (base/f'cluster_{c}/report.json').exists():time.sleep(15)
 if json.loads((base/f'cluster_{c}/report.json').read_text()).get('status')!='completed':continue
 for state in ['base','adapted']:
  with (R/f'logs/evaluate_adaptation_{model}_{c}_{state}.log').open('a') as f:
   result=subprocess.run([str(R/env/'bin/python'),'-u',str(R/'scripts/evaluate_adaptation_pair.py'),model,c,state],stdout=f,stderr=subprocess.STDOUT,timeout=7200)
  print('EVALUATION_EXIT',model,c,state,result.returncode,flush=True)
