import json,sys,os,hashlib,time
from pathlib import Path
import numpy as np,soundfile as sf
from scipy.signal import resample_poly
from math import gcd
R=Path('/root/autodl-tmp/hh2');D=R/'data/experimental_adaptation_native';O=Path('/root/autodl-fs/hh2/data/qwen_adaptation');O.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/'external/Qwen3-TTS'))
from qwen_tts import Qwen3TTSTokenizer
P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');protocol=json.loads((P/'protocol.json').read_text());rows=[json.loads(x) for x in (D/'manifest.jsonl').read_text().splitlines()]
refs={}
for c,info in protocol['clusters'].items():
 ref=info['reference'];x,sr=sf.read(D/'audio'/(ref['sample_id']+'.wav'));factor=gcd(sr,24000);out=O/f'reference_{c}_24k.wav';sf.write(out,resample_poly(x,24000//factor,sr//factor),24000,subtype='PCM_16');refs[c]=str(out)
tokenizer=Qwen3TTSTokenizer.from_pretrained('/root/autodl-fs/hh2/models/Qwen__Qwen3-TTS-12Hz-1.7B-Base/speech_tokenizer',device_map='cuda:0')
cache=O/'all_codes.jsonl';done={}
if cache.exists():done={r['id']:r for r in map(json.loads,cache.read_text().splitlines())}
pending=[r for r in rows if r['sample_id'] not in done];start=time.time()
for offset in range(0,len(pending),4):
 batch=pending[offset:offset+4];result=tokenizer.encode([r['audio'] for r in batch])
 with cache.open('a') as f:
  for row,code in zip(batch,result.audio_codes):
   out={'id':row['sample_id'],'audio':row['audio'],'text':row['text'],'ref_audio':refs[row['cluster']],'language':'Chinese','audio_codes':code.cpu().tolist(),'cluster':row['cluster'],'split':row['split']};f.write(json.dumps(out,ensure_ascii=False)+'\n');done[out['id']]=out
 print('ENCODED',len(done),len(rows),flush=True)
for c in ['0','1','2']:
 for split in ['train','validation','test']:
  selected=[done[r['sample_id']] for r in rows if r['cluster']==c and r['split']==split];(O/f'cluster_{c}_{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
(O/'completed.json').write_text(json.dumps({'records':len(done),'elapsed_seconds':time.time()-start,'native_sources':True,'reference_resampling':'scipy polyphase original to 24k PCM16'}))
