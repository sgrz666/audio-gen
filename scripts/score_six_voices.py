from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx
root=Path('research/public_hsk');p=root/'整卷留出验收';d=p/'GPU首次验证'
sp=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model='models/speaker/eres2net_base.onnx',num_threads=2,provider='cpu'))
def vec(path):
 s,x=wavfile.read(path);x=x.astype(np.float32)/32768;g=np.gcd(s,16000);x=resample_poly(x,16000//g,s//g);st=sp.create_stream();st.accept_waveform(16000,x);st.input_finished();v=np.array(sp.compute(st));return v/np.linalg.norm(v)
refs=np.stack([vec(root/f'voice_{i}.wav') for i in range(1,4)])
with (d/'音色逐条核查.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['样本','目标','最接近','目标余弦'])
 for k,r,t in json.loads((d/'题本.json').read_text(encoding='utf8')):
  sim=refs@vec(d/(k+'.wav'));w.writerow([k,r,'ABC'[sim.argmax()],round(sim['ABC'.index(r)],4)])

