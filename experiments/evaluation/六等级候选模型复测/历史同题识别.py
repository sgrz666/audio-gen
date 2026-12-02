"""Compare archived ref_1 first outputs with SenseVoice on CPU."""
import csv, ctypes, json, math, os, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
root=Path.cwd()
pkg=root/'.local_packages'
sys.path.insert(0,str(pkg))
dll=os.add_dll_directory(str(pkg/'onnxruntime/capi'))
ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'))
import sherpa_onnx
m=next(Path('models/asr').glob('*/model.int8.onnx'))
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
base=Path('evaluation/cloud/pro6000/evaluation/monday')
texts={r['case_id']:r['text'] for line in (base/'cases.jsonl').read_text(encoding='utf8').splitlines() if (r:=json.loads(line))}
def transcribe(f):
 sr,x=wavfile.read(f)
 if x.dtype.kind=='i':x=x.astype('f')/(1<<(8*x.dtype.itemsize-1))
 if x.ndim==2:x=x.mean(axis=1)
 g=math.gcd(sr,16000)
 s=rec.create_stream();s.accept_waveform(16000,resample_poly(x.astype('f'),16000//g,sr//g));rec.decode_stream(s)
 return s.result.text
def norm(t):return ''.join(c for c in t if c.isalnum()).lower()
ref=int(sys.argv[1]) if len(sys.argv)>1 else 1
assert ref in (1,2,3)
out=Path(__file__).with_name('Drama3与Ming历史同题识别'+('' if ref==1 else f'_ref{ref}')+'.csv')
files=sorted((base/f'fish_drama3_ref_{ref}').glob('*.wav'))
assert len(files)==36,len(files)
with out.open('w',encoding='utf-8-sig',newline='') as h:
 w=csv.writer(h);w.writerow(['题段_种子','原稿','Drama转写','Ming转写','Drama匹配','Ming匹配'])
 for f in files:
  t=texts[f.name.split('_')[0]]
  a=transcribe(f);b=transcribe(base/f'ming05_ref_{ref}'/f.name)
  w.writerow([f.stem,t,a,b,norm(t)==norm(a),norm(t)==norm(b)]);h.flush()

