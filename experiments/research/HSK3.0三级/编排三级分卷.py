from pathlib import Path
import csv,json,subprocess,sys,argparse
d=Path(__file__).resolve().parent;root=d.parents[1]
def read(n):return json.loads((d/n).read_text(encoding='utf8'))
r=read('CPU原声时间线.json');q=read('正题播放顺序.json')['事件'];rows=list(csv.DictReader((d/'分角色播读二校.csv').open(encoding='utf-8-sig')))
assets={};timeline=[]
def ids(pairs):
 out=[]
 for voice,text in pairs:
  assert voice in 'ABC' and text
  key=next((k for k,v in assets.items() if v==[voice,text]),None)
  if key is None:key=f's{len(assets)+1:03}';assets[key]=[voice,text]
  out.append(key)
 return out
def group(a,b,pairs):timeline.append(dict(start=r[a]['start'],end=r[b]['end'],clips=ids(pairs)))
def by(q):return [(x['项目音色候选'],x['校订稿']) for x in rows if x['题号']==q]
# Group reference segments so repeated material reuses precisely the same synthesis.
end_by_start={15:15,16:16,18:18,19:19,21:21,22:22,24:25,26:27,29:29,30:30,33:33,34:34,36:36,37:37,39:39,40:40,42:42,43:43,45:45,46:46,57:59,60:62,64:66,67:69,71:72,73:74,76:78,79:81,83:84,85:86,88:90,91:93,95:97,98:99,101:102,103:104,106:107,108:109,111:112,113:114,123:125,126:128,130:131,132:134,136:137,138:139,141:142,143:144,146:148,149:151,153:155,156:158,160:161,162:163,165:167,168:170,172:175,180:183,177:177,185:185,179:179,187:187}
covered=set()
for ev in q:
 a=next(i for i,v in enumerate(r) if v['start']==ev['起点秒']);b=end_by_start[a];group(a,b,by('–'.join(map(str,ev['题号']))));covered.update(range(a,b+1))
for a,b,pairs in [(11,11,[('A','喂，请问张经理在吗？'),('B','他正在开会，您半个小时以后再打，好吗？')]),(49,51,[('B','我需要搬一些椅子到楼上办公室，你能来帮忙吗？'),('A','没问题，我再叫几个人来帮你。'),('C','他们要把椅子搬到哪儿？')]),(117,118,[('A','那个年轻人刚来公司不久，很有工作热情，人也很聪明。'),('C','关于那个年轻人，可以知道什么？')])]:
 for off in [0,b-a+1]:group(a+off,b+off,pairs);covered.update(range(a+off,b+off+1))
for i,v in enumerate(r):
 if i not in covered and v['text']:group(i,i,[('C',v['text'].replace('h s k','HSK').replace('第六道十题','第六到十题'))])
timeline.sort(key=lambda e:e['start'])
for i,e in enumerate(timeline):e['pre_gap_s']=round(e['start']-(timeline[i-1]['end'] if i else r[2]['start']),2);assert e['pre_gap_s']>=0
assert len(q)==62 and all(any(t['clips'] for t in timeline if t['start']==e['起点秒']) for e in q)
(d/'Ming整卷清单.json').write_text(json.dumps(dict(assets=assets,timeline=timeline,opening='从首次欢迎词开始；未合成前导非文字音频',seed=17),ensure_ascii=False,indent=2),encoding='utf8')
if '--generate' in sys.argv:
 for k,(voice,text) in assets.items():
  wav=d/'ming_cpu'/f'{k}.wav'
  if wav.exists() and wav.with_suffix('.json').exists():continue
  subprocess.run([str(root/'.venv-ming/Scripts/python.exe'),str(root/'app/ming_segment.py'),voice,text,str(wav)],check=True)
if '--assemble' in sys.argv or '--generate' in sys.argv:
 import wave,hashlib
 import numpy as np
 from scipy.io import wavfile
 from scipy.signal import resample_poly
 from math import gcd
 tmp=d/'三级Ming合成卷.partial.wav'
 with wave.open(str(tmp),'wb') as w:
  w.setparams((1,2,48000,0,'NONE','not compressed'))
  for event in timeline:
   w.writeframes(b'\0\0'*round(event['pre_gap_s']*48000))
   for idx,k in enumerate(event['clips']):
    wav=d/'ming_cpu'/f'{k}.wav';receipt=json.loads(wav.with_suffix('.json').read_text(encoding='utf8'))
    assert receipt['sha256']==hashlib.sha256(wav.read_bytes()).hexdigest()
    sr,v=wavfile.read(wav);assert v.ndim==1 and v.dtype==np.int16
    if idx:w.writeframes(b'\0\0'*9600)
    g=gcd(sr,48000);w.writeframes(np.clip(np.rint(resample_poly(v.astype(float),48000//g,sr//g)),-32768,32767).astype('<i2').tobytes())
 tmp.replace(d/'三级Ming合成卷.wav')
print(len(assets),len(timeline))

