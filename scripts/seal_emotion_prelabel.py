import hashlib,json,subprocess,tarfile,time
from pathlib import Path
r=Path('/root/autodl-tmp/hh2');o=r/'evaluation/emotion_prelabel'
assert (o/'completed.json').exists(),'Batch has not completed'
rows=[json.loads(x) for x in (o/'candidates.jsonl').read_text().splitlines()]
ids=[x['sample_id'] for x in rows];assert len(ids)==len(set(ids))==7046
expected={x['sample_id']:x for x in map(json.loads,Path('/root/autodl-fs/hh2/data/emotion_inputs/manifest.jsonl').read_text().splitlines())};assert set(ids)==set(expected)
for x in rows:
 assert x['input_sha256']==expected[x['sample_id']]['input_sha256']
 if x['status']=='predicted_unverified':assert len(x['scores'])==len(x['labels'])==9
summary={'records':len(rows),'failures':sum(x['status']=='failed' for x in rows),'training_ready':sum(x['training_ready'] for x in rows),'human_approved':0,'labels_are_candidates_only':True}
(o/'integrity_summary.json').write_text(json.dumps(summary,indent=2))
p=subprocess.run([str(r/'env-emotion/bin/python'),'-m','pip','freeze'],capture_output=True,text=True,check=True);(o/'environment_freeze.txt').write_text(p.stdout)
files=list(o.glob('*'))+[r/'scripts/run_emotion_prelabel.py',r/'scripts/launch_emotion_when_uploaded.py',r/'logs/emotion_prelabel.log']
manifest=[{'path':str(p.relative_to(r)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files if p.is_file()]
(o/'backup_manifest.json').write_text(json.dumps(manifest,indent=2));files.append(o/'backup_manifest.json')
a=Path('/root/autodl-fs/hh2/results/emotion_prelabel_final.tar.gz')
with tarfile.open(a,'w:gz') as t:
 for p in files:
  if p.is_file():t.add(p,arcname=str(p.relative_to(r)))
receipt={'bytes':a.stat().st_size,'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'files':len(files),'summary':summary};a.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
