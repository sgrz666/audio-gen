from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
from scipy.io.wavfile import read
d=Path(__file__).parent;m=next(Path('models/asr').glob('*/model.int8.onnx'));r=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
results=[]
for p in sorted(d.glob('微调CPU_*.wav')):
 sr,x=read(p);s=r.create_stream();s.accept_waveform(sr,x.astype('float32')/32768);r.decode_stream(s);results.append([p.name,s.result.text,len(x)/sr])
print(json.dumps(results,ensure_ascii=True));(d/'首次生成转写.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
