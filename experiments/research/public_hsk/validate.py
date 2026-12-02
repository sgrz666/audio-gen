from pathlib import Path
import sys,csv,json,subprocess,random,html
from scipy.io import wavfile
from scipy.signal import resample_poly
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from verify_speakers import np,sherpa_onnx
d=root/'research/public_hsk';out=d/'voice_validation';out.mkdir(exist_ok=True)
cloud=Path(r'C:/Users/dragoncat/.codex/visualizations/2026/11/11/01a1c948-0318-7181-bfff-c3b515fcd6b5/emergency_backup/adaptation_evaluation')
e=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(root/'models/speaker/eres2net_base.onnx'),num_threads=2,provider='cpu'))
def emb(x):
 s=e.create_stream();s.accept_waveform(16000,x.astype('float32'));s.input_finished();v=np.asarray(e.compute(s));return v/np.linalg.norm(v)
def wave(p):
 sr,x=wavfile.read(p);x=x.astype('float32')/(32768 if x.dtype==np.int16 else 1);g=np.gcd(sr,16000);return resample_poly(x,16000//g,sr//g)
def save(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
import zipfile,io
old=[]
for k in ['HSK4-4_Q05_U02','HSK5-3_Q31_U02','HSK4-3_Q38_U01']:
 for p in sorted((root/'data/考试数据').glob('*.zip')):
  with zipfile.ZipFile(p) as z:
   hits=[n for n in z.namelist() if n.endswith('/'+k+'.wav')]
   if hits:old.append(emb(wave(io.BytesIO(z.read(hits[0])))));break
seg=list(csv.DictReader((d/'segments.csv').open()));refs={a:[] for a in 'ABC'};rr=[]
for p in sorted(d.glob('*.mp3')):
 data=subprocess.check_output([str(root/'.venv-tts/Scripts/python.exe'),'-c',"import soundfile as s,sys,numpy as n;from scipy.signal import resample_poly;x,sr=s.read(sys.argv[1],always_2d=True,dtype='float32');g=n.gcd(sr,16000);sys.stdout.buffer.write(resample_poly(x.mean(1),16000//g,sr//g).astype('<f4').tobytes())",str(p)])
 x=np.frombuffer(data,'<f4')
 for a,k in zip('ABC','201'):
  cand=[r for r in seg if r['exam']==p.stem and r['cluster']==k];r=min(cand,key=lambda r:abs(float(r['end_s'])-float(r['start_s'])-5))
  y=x[round(float(r['start_s'])*16000):round(float(r['end_s'])*16000)];v=emb(y);scores=np.array(old)@v
  refs[a].append(v);rr.append(dict(**r,target=a,nearest='ABC'[scores.argmax()],cosine=float(scores.max())))
save('references.csv',rr);cent=np.array([np.mean(refs[a],0) for a in 'ABC']);cent/=np.linalg.norm(cent,axis=1)[:,None]
rows=[];panel=['<meta charset=utf-8><title>B、C 同题听审</title><h1>B、C 同题听审</h1><p>每题先听原声，再听两版。记录哪版更像原声、是否错漏字、断尾或有杂音；均可或均不可也请记录。</p>'];key=[];rng=random.Random(20261115)
for a,k in zip('ABC',[1,0,2]):
 for model,state in [('ming05','adapted'),('ming05','base'),('voxcpm2','base'),('qwen17','base')]:
  folder=cloud/model/f'cluster_{k}'/state
  for p in sorted(folder.glob('*_seed17.wav')):
   scores=cent@emb(wave(p));rows.append(dict(voice=a,model=model,state=state,file=p.name,target=float(scores['ABC'.index(a)]),nearest='ABC'[scores.argmax()],margin=float(scores['ABC'.index(a)]-max(np.delete(scores,'ABC'.index(a))))))
 if a!='A':
  panel.append(f'<h2>项目音色 {a}</h2>参考原声 <audio controls src="../voice_{2 if a=="B" else 3}.wav"></audio>')
  for name in ['D052_seed43','D056_seed29','D022_seed17']:
   order=['base','adapted'];rng.shuffle(order);panel.append(f'<h3>{name}</h3>')
   for label,state in zip('甲乙',order):
    p=cloud/'ming05'/f'cluster_{k}'/state/(name+'.wav');assert p.exists();panel.append(f'{label} <audio controls preload="none" src="{p.as_uri()}"></audio>');key.append(dict(voice=a,item=name,label=label,state=state))
save('scores.csv',rows);save('blind_key.csv',key);(out/'BC听审.html').write_text(''.join(panel),encoding='utf-8')
from collections import Counter
print('references',Counter((r['target'],r['nearest']) for r in rr))
for m,s in sorted({(r['model'],r['state']) for r in rows}):
 v=[r for r in rows if (r['model'],r['state'])==(m,s)];print(m,s,len(v),sum(r['nearest']==r['voice'] for r in v),[(a,round(np.median([r['target'] for r in v if r['voice']==a]),3)) for a in 'ABC'])
