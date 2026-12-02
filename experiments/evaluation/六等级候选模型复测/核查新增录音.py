"""Transcribe local six-level benchmark files with SenseVoice on CPU."""
import hashlib, csv, ctypes, json, math, os, sys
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
def transcribe(f):
 sr,x=wavfile.read(f)
 if x.dtype.kind=='i':x=x.astype('f')/(1<<(8*x.dtype.itemsize-1))
 if x.ndim==2:x=x.mean(axis=1)
 g=math.gcd(sr,16000)
 s=rec.create_stream();s.accept_waveform(16000,resample_poly(x.astype('f'),16000//g,sr//g));rec.decode_stream(s)
 return s.result.text
def norm(t):return ''.join(c for c in t if c.isalnum()).lower()

base=Path(__file__).resolve().parent/'cloud1129'
cases={r['case_id']:r['text'] for r in map(json.loads,(base/'cases.jsonl').read_text(encoding='utf8').splitlines())}
cache_path=base/'识别缓存.json'
cache=json.loads(cache_path.read_text(encoding='utf8')) if cache_path.exists() else {}
rows=[]
for model in ('drama','audio8','breeze','tiny','drama_long'):
    for file in sorted((base/model).rglob('*.wav')):
        key=file.stem.split('_seed')[0]
        if key not in cases:continue
        t=cases[key];digest=hashlib.sha256(file.read_bytes()).hexdigest()
        if digest not in cache:
            cache[digest]=transcribe(file)
            cache_path.write_text(json.dumps(cache,ensure_ascii=False),encoding='utf8')
        a=cache[digest]
        rows.append([model,key,file.stem,t,a,norm(t)==norm(a)])
    subset=[r for r in rows if r[0]==model]
    print(model,len(subset),sum(r[-1] for r in subset),flush=True)
with (base/'云端候选逐段识别.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.writer(h);w.writerow(['模型','题段','音频','原文','识别','全文一致']);w.writerows(rows)

