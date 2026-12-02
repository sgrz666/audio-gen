from pathlib import Path
import sys,os,ctypes,json,time,wave,hashlib,re,unicodedata
import numpy as np
from scipy.signal import resample_poly
from math import gcd
d=Path(__file__).resolve().parent;r=d.parents[1];pkg=r/'.local_packages';sys.path.insert(0,str(pkg));dll=os.add_dll_directory(str(pkg/'onnxruntime/capi'));ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'))
import sherpa_onnx
m=next((r/'models/asr').glob('*/model.int8.onnx'));rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=1,provider='cpu',language='zh',use_itn=False)
assets=json.loads((d/'Ming整卷清单.json').read_text(encoding='utf8'))['assets'];out=d/'CPU生成质检.json';results={}
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).lower() if c.isalnum())
while len(results)<len(assets):
 for k,(role,text) in assets.items():
  f=d/'ming_cpu'/(k+'.wav');p=f.with_suffix('.json')
  if k in results or not p.exists():continue
  try:a=json.loads(p.read_text(encoding='utf8'))
  except (ValueError,PermissionError):continue
  with wave.open(str(f)) as w:
   rate=w.getframerate();v=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f')/32768
  g=gcd(rate,16000);s=rec.create_stream();s.accept_waveform(16000,resample_poly(v,16000//g,rate//g));rec.decode_stream(s)
  results[k]=dict(text=text,asr=s.result.text,seconds=round(len(v)/rate,3),text_match=norm(s.result.text)==norm(text),budget_reached=a['budget_reached'],integrity_ok=a['role']==role and a['text']==text and hashlib.sha256(f.read_bytes()).hexdigest()==a['sha256'])
  tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(out)
 if len(results)<len(assets):time.sleep(25)
