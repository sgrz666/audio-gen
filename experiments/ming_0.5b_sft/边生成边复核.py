from pathlib import Path
import sys,json,csv,hashlib,collections
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from verify_speakers import sherpa_onnx,np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
d=Path(__file__).parent/'本机边界42'
model=next((root/'models/asr').glob('*/model.int8.onnx'))
r=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(model.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
def norm(t):return ''.join(c.lower() for c in t if c.isalnum())
scores=[]
import time
def pending():
 seen=set(); deadline=time.monotonic()+7200
 while len(seen)<42 and time.monotonic()<deadline:
  for line in (d/'attempts.jsonl').read_text(encoding='utf8').splitlines():
   try: x=json.loads(line)
   except ValueError: continue
   if x['audio'] not in seen:
    seen.add(x['audio']);yield x
  if len(seen)<42:time.sleep(3)
 assert len(seen)==42
for x in pending():
 p=d/x['audio'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['audio_sha256']
 sr,a=read(p);a=a.astype('float32')/32768;st=r.create_stream();st.accept_waveform(sr,a);r.decode_stream(st);ref=norm(x['text']);hyp=norm(st.result.text);scores.append(dict(**x,transcript=st.result.text,head=hyp[:1]==ref[:1],tail=hyp[-3:]==ref[-3:],exact=ref==hyp,duration=round(len(a)/sr,2)))
 with (d/'转写进度.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(scores[-1],ensure_ascii=False)+'\n')
with (d/'首次生成逐条结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=scores[0].keys());w.writeheader();w.writerows(scores)
for v in (False,True):
 a=[x for x in scores if x['boundary']==v];print(v,len(a),[sum(x[k] for x in a) for k in ('head','tail','exact')],[(x['case_id'],x['seed'],x['transcript']) for x in a if not x['exact']])

