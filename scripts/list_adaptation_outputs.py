import json,hashlib
from pathlib import Path
B=Path('/root/autodl-fs/hh2/results/adaptation_evaluation');files=[];configs={}
for path in B.glob('*/cluster_*/*/attempts.jsonl'):
 for line in path.read_text().splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r.get('runtime_status')=='generated':files.append({'path':(path.parent/r['audio']).relative_to(B).as_posix(),'sha256':r['audio_sha256'],'record':r})
for name in ['config.json','completed.json']:
 for path in B.glob('*/cluster_*/*/'+name):
  try:configs[path.relative_to(B).as_posix()]=json.loads(path.read_text())
  except json.JSONDecodeError:pass
print(json.dumps({'files':files,'configs':configs},ensure_ascii=False))
