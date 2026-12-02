"""Compare target-reference cosine scores on the same A/B/C exam segments."""
import csv, ctypes, json, math, os, sys, statistics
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
d=Path(__file__).resolve().parent
base=d/'cloud1129'
encoder=sys.argv[1] if len(sys.argv)>1 else 'campplus'
assert encoder in ('campplus','eres2net_base')
model=next((root/'models/speaker').rglob(encoder+'.onnx'))
ext=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model),num_threads=2,provider='cpu'))
def vector(p):
 sr,x=wavfile.read(p)
 if x.dtype.kind=='i':x=x.astype('f')/(1<<(8*x.dtype.itemsize-1))
 if x.ndim==2:x=x.mean(axis=1)
 g=math.gcd(sr,16000)
 st=ext.create_stream();st.accept_waveform(16000,resample_poly(x.astype('f'),16000//g,sr//g));st.input_finished()
 v=np.asarray(ext.compute(st));return v/np.linalg.norm(v)
refs={r['role']:vector(root/'audit/experimental_adaptation_native/audio'/r['audio']) for r in json.loads((base/'cloud_reference_manifest.json').read_text(encoding='utf8'))}
dirs={'Ming微调':next((root/'research/public_hsk').rglob('六等级24题首次验收/题本.json')).parent,'Kitten':root/'evaluation/kitten2_cpu',**{m:base/m for m in ['drama','audio8','tiny','breeze']}}
targets={r['case_id']:r['category'] for r in map(json.loads,(base/'cases.jsonl').read_text(encoding='utf8').splitlines())}
rows=[]
for model,folder in dirs.items():
 for p in sorted(folder.rglob('*.wav') if folder.parent==base else folder.glob('*.wav')):
  key=p.stem.split('_seed')[0]
  if key not in targets:continue
  v=vector(p);scores={k:float(v@r) for k,r in refs.items()};role=targets[key]
  rows.append([model,key,role,scores[role],max(scores,key=scores.get),*scores.values()])
 group=[r for r in rows if r[0]==model]
 if group:print(model,len(group),statistics.median(x[3] for x in group),sum(x[2]==x[4] for x in group),flush=True)
filename='目标音色相似度.csv' if encoder=='campplus' else '目标音色相似度_ERes2Net.csv'
with (base/filename).open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['模型','题段','目标角色','目标余弦','三选一最近参考','与A','与B','与C']);w.writerows(rows)
