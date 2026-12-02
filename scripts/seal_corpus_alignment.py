import hashlib,json,tarfile
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');O=R/'evaluation/corpus_alignment';assert (O/'completed.json').exists()
rows=[json.loads(x) for x in (O/'alignments.jsonl').read_text().splitlines()];expected={x['sample_id']:x for x in map(json.loads,Path('/root/autodl-fs/hh2/data/emotion_inputs/manifest.jsonl').read_text().splitlines())}
assert len(rows)==len({x['sample_id'] for x in rows})==len(expected)==7046
for x in rows:assert x['input_sha256']==expected[x['sample_id']]['input_sha256']
summary={'records':len(rows),'failures':sum(x['status']=='failed' for x in rows),'human_verified':0,'alignment_is_not_transcript_verification':True};(O/'integrity_summary.json').write_text(json.dumps(summary,indent=2))
files=list(O.glob('*.json'))+list(O.glob('*.jsonl'))+[R/'scripts/run_corpus_alignment.py',R/'logs/corpus_alignment.log']
manifest=[{'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files];(O/'backup_manifest.json').write_text(json.dumps(manifest,indent=2));files.append(O/'backup_manifest.json')
a=Path('/root/autodl-fs/hh2/results/corpus_alignment_final.tar.gz')
with tarfile.open(a,'w:gz') as t:
 for p in files:t.add(p,arcname=str(p.relative_to(R)))
rec={'bytes':a.stat().st_size,'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'files':len(files),'summary':summary};a.with_suffix('.receipt.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec))
