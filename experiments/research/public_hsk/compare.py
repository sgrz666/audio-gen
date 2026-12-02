from pathlib import Path
import sys,subprocess,csv,json
from collections import Counter
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from verify_speakers import np,sherpa_onnx,AgglomerativeClustering
from scipy.ndimage import binary_closing
from scipy.io.wavfile import write
d=Path(__file__).parent
e=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(root/'models/speaker/campplus.onnx'),num_threads=2,provider='cpu'))
vec=[];rows=[];clips=[]
for p in sorted(d.glob('*.mp3')):
 data=subprocess.check_output([str(root/'.venv-tts/Scripts/python.exe'),'-c',"import soundfile as s,sys,numpy as n;from scipy.signal import resample_poly;x,sr=s.read(sys.argv[1],always_2d=True,dtype='float32');g=n.gcd(sr,16000);sys.stdout.buffer.write(resample_poly(x.mean(1),16000//g,sr//g).astype('<f4').tobytes())",str(p)])
 x=np.frombuffer(data,dtype='<f4')
 frames=x[:len(x)//320*320].reshape(-1,320)
 mask=binary_closing(np.mean(frames**2,axis=1)>0.00012,structure=np.ones(18))
 edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
 for a,b in edges:
  if not 2.5<=(b-a)*.02<=14:continue
  y=x[a*320:b*320];st=e.create_stream();st.accept_waveform(16000,y);st.input_finished();v=np.asarray(e.compute(st));vec.append(v/np.linalg.norm(v));rows.append((p.stem,a*.02,b*.02));clips.append(y)
X=np.asarray(vec)
def groups(t):return AgglomerativeClustering(n_clusters=None,distance_threshold=t,metric='cosine',linkage='average').fit_predict(X)
report={}
for t in [.30,.40,.50]:
 labels=groups(t);report[str(t)]=Counter(map(int,labels)).most_common()
lab=groups(.40)
with (d/'segments.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['exam','start_s','end_s','cluster']);w.writerows([*r,int(l)] for r,l in zip(rows,lab))
top=[]
for rank,(k,n) in enumerate(Counter(lab).most_common(3),1):
 ids=np.where(lab==k)[0];i=ids[np.argmax(X[ids]@X[ids].mean(0))];write(d/f'voice_{rank}.wav',16000,(np.clip(clips[i],-1,1)*32767).astype('int16'));top.append([rank,int(k),n,dict(Counter(rows[j][0] for j in ids)),rows[i]])
(d/'selection.json').write_text(json.dumps(dict(method='CAM++ average cosine linkage, 20ms energy frames, 360ms gap closing, 2.5-14s segments; repetitions included',sensitivity=report,top=top),indent=2));print(len(rows),top,[(t,len(v),sum(n>=10 for _,n in v)) for t,v in report.items()])


