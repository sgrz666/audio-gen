from pathlib import Path
import csv,sys,json,statistics as stat
root=Path.cwd();sys.path.insert(0,str(root/'scripts'))
from verify_speakers import sherpa_onnx,np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
d=Path(__file__).parent/'本机边界42'
model=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(root/'models/speaker/eres2net_base.onnx'),num_threads=2,provider='cpu'))
def vector(p):
 sr,x=read(p);g=np.gcd(sr,16000);x=resample_poly(x.astype('float32')/32768,16000//g,sr//g)
 stream=model.create_stream();stream.accept_waveform(16000,x);stream.input_finished();v=np.array(model.compute(stream));return v/np.linalg.norm(v)
refs=np.stack([vector(root/f'research/public_hsk/voice_{i}.wav') for i in [1,2,3]])
rows=[]
for x in map(json.loads,(d/'attempts.jsonl').read_text(encoding='utf8').splitlines()):
 scores=refs@vector(d/x['audio']);rows.append([x['audio'],x['boundary'],'ABC'[scores.argmax()],*scores])
assert len(rows)==42
with (d/'声纹对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['音频','参考末尾补句号','最近音色','A','B','C']);w.writerows(rows)
print([(b,sum(x[2]=='B' for x in rows if x[1]==b),round(stat.median(x[4] for x in rows if x[1]==b),3)) for b in (False,True)])
