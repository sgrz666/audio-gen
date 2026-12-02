import json,subprocess,time
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');O=Path('/root/autodl-fs/hh2/data/moss4_adaptation');O.mkdir(parents=True,exist_ok=True);D=R/'data/experimental_adaptation_native';P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');protocol=json.loads((P/'protocol.json').read_text());rows=[json.loads(x) for x in (D/'manifest.jsonl').read_text().splitlines()]
raw=O/'all_raw.jsonl';raw.write_text(''.join(json.dumps({'id':r['sample_id'],'text':r['text'],'audio':r['audio'],'language':'Chinese','ref_audio':str(D/'audio'/(protocol['clusters'][r['cluster']]['reference']['sample_id']+'.wav'))},ensure_ascii=False)+'\n' for r in rows))
subprocess.run([str(R/'env-moss/bin/python'),'-u','moss_tts_local_v1.5/finetuning/prepare_data.py','--model-path','/root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-TTS-Local-Transformer-v1.5','--codec-path','/dev/shm/hh2/models/OpenMOSS-Team__MOSS-Audio-Tokenizer-v2','--codec-weight-dtype','fp32','--codec-compute-dtype','bf16','--codec-attn-implementation','sdpa','--device','cuda:0','--input-jsonl',str(raw),'--output-jsonl',str(O/'all_prepared.jsonl'),'--batch-size','2'],cwd=R/'external/MOSS-TTS',check=True)
prepared={r['id']:r for r in map(json.loads,(O/'all_prepared.jsonl').read_text().splitlines())};assert len(prepared)==len(rows)
for c in ['0','1','2']:
 for split in ['train','validation','test']:
  selected=[prepared[r['sample_id']] for r in rows if r['cluster']==c and r['split']==split];(O/f'cluster_{c}_{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
(O/'completed.json').write_text(json.dumps({'records':len(prepared),'same_ids':True}))

