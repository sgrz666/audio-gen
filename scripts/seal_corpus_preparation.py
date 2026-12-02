"""Seal complete local ASR and corpus-preparation metadata, without public model weights."""
import hashlib,json,tarfile,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'audit/corpus_asr';rows=[]
for i in range(4):
 s=json.loads((P/f'status_{i}.json').read_text());assert s['records']==s['planned'] and s['new_failures']==0
 rows.extend(json.loads(x) for x in (P/f'transcripts_{i}.jsonl').read_text(encoding='utf-8').splitlines())
expected={x['sample_id']:x for x in map(json.loads,(R/'audit/emotion_inputs/manifest.jsonl').read_text(encoding='utf-8').splitlines())};assert len(rows)==len({x['sample_id'] for x in rows})==len(expected)==7046
for x in rows:assert x['input_sha256']==expected[x['sample_id']]['input_sha256'] and x['status']=='transcribed_unverified'
(P/'completed.json').write_text(json.dumps({'records':len(rows),'failures':0,'human_approved':0,'updated':datetime.datetime.now().astimezone().isoformat()},indent=2),encoding='utf-8')
folders=['audit/corpus_asr','audit/training_readiness','research/emotion_prelabel','research/alignment','research/vad'];files=[]
for folder in folders:
 for p in (R/folder).rglob('*'):
  if p.is_file() and p.name!='metadata_backup_manifest.json' and p.suffix not in ['.pt','.onnx','.pyc']:files.append(p)
for name in ['audit/emotion_inputs/manifest.jsonl','audit/emotion_inputs/preprocessing.json','audit/emotion_inputs.tar.receipt.json','scripts/transcribe_corpus.py','scripts/build_training_readiness.py','scripts/build_corpus_review.py','scripts/build_timing_candidates.py','scripts/summarize_corpus_differences.py']:files.append(R/name)
for name in ['corpus_alignment','corpus_vad']:
 files.extend(p for p in (R/'evaluation/cloud/pro6000/evaluation'/name).glob('*') if p.is_file())
files=sorted(set(files));manifest=[{'path':p.relative_to(R).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
a=R/'delivery/语料准备元数据_20261113.tar.gz'
manifest_path=R/'audit/training_readiness/metadata_backup_manifest.json';manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
with tarfile.open(a,'w:gz') as t:
 for p in files:t.add(p,arcname=p.relative_to(R).as_posix())
 if manifest_path not in files:t.add(manifest_path,arcname=manifest_path.relative_to(R).as_posix())
with tarfile.open(a) as t:
 for x in manifest:
  b=t.extractfile(x['path']).read();assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256']
receipt={'archive':str(a),'bytes':a.stat().st_size,'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'files':len(manifest),'full_source_audio':'Original ZIPs in data/考试数据; 16k inputs in audit/emotion_inputs.tar.gz (separate archive, not duplicated here)','all_records':7046,'verified':True};a.with_suffix('.receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=True))
