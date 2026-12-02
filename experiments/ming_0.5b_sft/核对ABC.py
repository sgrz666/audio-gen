from pathlib import Path
import csv,json,sys,time,hashlib
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from verify_speakers import sherpa_onnx,np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
d=Path(__file__).resolve().parent
model=next((root/'models/asr').glob('*/model.int8.onnx'))
asr=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(model.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
sp=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(root/'models/speaker/eres2net_base.onnx'),num_threads=2,provider='cpu'))
def vector(sr,x):
 g=np.gcd(sr,16000);y=resample_poly(x,16000//g,sr//g);s=sp.create_stream();s.accept_waveform(16000,y);s.input_finished();v=np.array(sp.compute(s));return v/np.linalg.norm(v)
def audio(p):
 sr,x=read(p);return sr,x.astype('float32')/32768
refs=np.stack([vector(*audio(d.parent/f'voice_{i}.wav')) for i in range(1,4)])
norm=lambda s:''.join(c.lower() for c in s if c.isalnum())
seen=set();out=d/'ABC逐条实测.csv'
with out.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['role','case','seed','boundary','first','last3','exact','nearest','target_cosine','reference','transcript','path']);f.flush()
 while len(seen)<144:
  for role,folder in [('B','本机边界42'),('C','首次验证_C'),('A','首次验证_A'),('B','首次验证_B')]:
   log=d/folder/'attempts.jsonl'
   if not log.exists():continue
   for line in log.read_text(encoding='utf8').splitlines():
    try:x=json.loads(line)
    except ValueError:continue
    p=log.parent/x['audio']
    if p in seen:continue
    assert hashlib.sha256(p.read_bytes()).hexdigest()==x['audio_sha256'];sr,y=audio(p)
    st=asr.create_stream();st.accept_waveform(sr,y);asr.decode_stream(st);t=st.result.text;h=norm(t);v=norm(x['text']);ss=refs@vector(sr,y)
    w.writerow([role,x['case_id'],x['seed'],int(x['boundary']),int(h[:1]==v[:1]),int(h[-3:]==v[-3:]),int(h==v),'ABC'[ss.argmax()],round(ss['ABC'.index(role)],4),x['text'],t,str(p.relative_to(d))]);f.flush();seen.add(p)
  if len(seen)<144:time.sleep(2)
