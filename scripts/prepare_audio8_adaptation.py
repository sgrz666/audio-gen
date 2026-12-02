import json,subprocess,sys,time
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');O=Path('/root/autodl-fs/hh2/data/audio8_adaptation');O.mkdir(parents=True,exist_ok=True);D=R/'data/experimental_adaptation_native';P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');protocol=json.loads((P/'protocol.json').read_text());rows=[json.loads(x) for x in (D/'manifest.jsonl').read_text().splitlines()]
raw=O/'all_raw.jsonl';raw.write_text(''.join(json.dumps({'id':r['sample_id'],'text':r['text'],'audio':r['audio'],'reference_audio':str(D/'audio'/(protocol['clusters'][r['cluster']]['reference']['sample_id']+'.wav')),'reference_text':protocol['clusters'][r['cluster']]['reference']['text']},ensure_ascii=False)+'\n' for r in rows))
subprocess.run([str(R/'env-audio8/bin/python'),'-u','audio8_tts_prepare.py','--model','/root/autodl-fs/hh2/models/Edge0__Audio8-TTS-Realistic-Air','--input-jsonl',str(raw),'--output-jsonl',str(O/'all_prepared.jsonl'),'--batch-size','4'],cwd=R/'external/Audio8_TTS',check=True)
prepared={r['id']:r for r in map(json.loads,(O/'all_prepared.jsonl').read_text().splitlines())};assert len(prepared)==len(rows)
for c in ['0','1','2']:
 for split in ['train','validation','test']:
  selected=[prepared[r['sample_id']] for r in rows if r['cluster']==c and r['split']==split];(O/f'cluster_{c}_{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
(O/'completed.json').write_text(json.dumps({'records':len(prepared),'same_ids':True}))
