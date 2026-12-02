import json,hashlib,subprocess,sys,os
from pathlib import Path
R=Path('/root/autodl-tmp/hh2'); D=R/'data/experimental_adaptation_native'; O=Path('/root/autodl-fs/hh2/data/ming_adaptation');O.mkdir(parents=True,exist_ok=True)
rows=[json.loads(x) for x in (D/'manifest.jsonl').read_text().splitlines()]
for r in rows: assert hashlib.sha256(Path(r['audio']).read_bytes()).hexdigest()==r['original_sha256']
for c in ['0','1','2']:
 for split in ['train','validation','test']:
  selected=[r for r in rows if r['cluster']==c and r['split']==split]; raw=O/f'cluster_{c}_{split}_raw.jsonl';out=O/f'cluster_{c}_{split}.jsonl'
  raw.write_text(''.join(json.dumps({'id':r['sample_id'],'audio':r['audio'],'text':r['text'],'language':'Chinese','task':'tts','speaker_condition':'target'},ensure_ascii=False)+'\n' for r in selected))
  if not out.exists(): subprocess.run([str(R/'env-ming/bin/python'),'-m','sft.prepare','--model_path',str(R/'models/Ming-3.0-tts-0.5b'),'--data',str(raw),'--output',str(out),'--cache_speakers'],cwd=R/'external/Ming-3.0-tts',check=True)
  summary=json.loads(out.with_suffix('.summary.json').read_text());assert summary['accepted']==len(selected),(c,split,summary)
  print('PREPARED',c,split,len(selected),flush=True)
(O/'completed.json').write_text(json.dumps({'counts':len(rows),'native_audio_sha256_verified':True}))
