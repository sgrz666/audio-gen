from pathlib import Path
import sys,json,html
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
R=Path.cwd();sys.path.insert(0,str(R/'app'))
from exam_pipeline import make_plan,compose,file_hash
d=R/'app/examples/ming_abc';p=json.loads((d/'原卷计划.json').read_text(encoding='utf8'));r=json.loads((d/'原卷.receipt.json').read_text(encoding='utf8'))
new=d/'男声原文复录.wav';info=json.loads(new.with_suffix('.json').read_text(encoding='utf8'));loc='听力/1/3'
p['controls'][loc].update(seed=29,MAX_CACHE_LEN=768)
plan=make_plan(p['manuscript'],p['template'],p['voices'],p['model'],p['controls'])
s=next(s for s in plan['segments'] if loc in s['locations']);assert s['request']['text']==info['text'] and file_hash(new)==info['sha256']
sr,x=wavfile.read(new);g=gcd(sr,48000);out=d/'48k'/('复录_'+info['sha256']+'.wav')
wavfile.write(out,48000,np.clip(np.rint(resample_poly(x.astype(float),48000//g,sr//g)),-32768,32767).astype('<i2'))
idx=r['audio_sources'];idx[s['key']]={'request':s['request'],'path':str(out),'sha256':file_hash(out),'source':str(new.relative_to(R)),'source_sha256':info['sha256']}
result=compose(plan,idx,d/'原文复录卷.wav')
assert sum(a.get('key')!=b.get('key') for a,b in zip(r['timeline'],result['timeline']))==2
page=d/'样卷.html';body=page.read_text(encoding='utf8')
body=body.replace('<h2>样卷</h2>','<h2>原文复录候选</h2><p>第一题男声末轮保持原文，换种子重新生成。请核对“嗯，那我”是否只听到一个“那”。</p><audio controls src="男声原文复录.wav"></audio><p>复录整卷</p><audio controls src="原文复录卷.wav"></audio><h2>原卷 · 已确认“那”叠读</h2>')
(d/'那字复录对照.html').write_text(body,encoding='utf8')

