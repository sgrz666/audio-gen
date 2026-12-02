import sys,time,json,wave,csv
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
p=Path('research/public_hsk/整卷留出验收/时长压力');m=next(Path('models/asr').glob('*/model.int8.onnx'))
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
norm=lambda s: ''.join(c for c in s if c.isalnum());rows={}
while True:
 for meta in sorted(p.glob('*_*.json')):
  if meta.stem in rows:continue
  r=json.loads(meta.read_text(encoding='utf8'));path=meta.with_suffix('.wav')
  if r['status']!='generated':rows[meta.stem]=dict(status=r['status'],reason=r['reason']);continue
  with wave.open(str(path)) as a:sr=a.getframerate();x=np.frombuffer(a.readframes(a.getnframes()),dtype='<i2').astype('float32')/32768
  n=round(sr*.01);frames=x[:len(x)//n*n].reshape(-1,n);db=10*np.log10(np.mean(frames*frames,axis=1)+1e-12);v=np.flatnonzero(db>max(-55,np.percentile(db,95)-34))
  st=rec.create_stream();st.accept_waveform(sr,x);rec.decode_stream(st);t=st.result.text
  rows[meta.stem]=dict(status='scored',spoken_span=round((v[-1]-v[0]+1)*n/sr,3) if len(v) else 0,asr=t,reference=r['text'],exact=norm(t)==norm(r['text']),last8=norm(t)[-8:]==norm(r['text'])[-8:])
  (p/'逐段首轮识别.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
 if len(rows)>=69:break
 time.sleep(10)
