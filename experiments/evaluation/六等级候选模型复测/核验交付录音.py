from pathlib import Path
import json,csv,hashlib,wave
from scipy.io import wavfile
import numpy as np
d=Path(__file__).resolve().parent/'cloud1129'
cases={json.loads(l)['case_id'] for l in (d/'cases.jsonl').read_text().splitlines()}
rows=[]
for model in ['drama','audio8','breeze','tiny','drama_long','breeze_latency']:
 paths=sorted((d/model).rglob('*.wav'))
 stems={p.stem.split('_seed')[0] for p in paths}
 assert stems<=cases and (len(paths)==len(stems)==30 if model in ('drama','audio8','breeze','tiny') else len(paths)==(12 if model=='drama_long' else 3)),(model,len(paths))
 for p in paths:
  sr,x=wavfile.read(p)
  if x.dtype.kind=='i':x=x.astype(np.float32)/(1<<(8*x.dtype.itemsize-1))
  assert x.ndim==1 and len(x)>0 and np.isfinite(x).all() and np.max(np.abs(x))>.001
  rows.append([model,p.relative_to(d).as_posix(),sr,round(len(x)/sr,4),hashlib.sha256(p.read_bytes()).hexdigest()])
with (d/'本地音频校验.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['批次','音频','采样率','时长秒','SHA256']);w.writerows(rows)
print(len(rows))
