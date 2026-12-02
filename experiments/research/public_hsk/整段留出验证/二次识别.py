import sys,json,wave
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
p=next(Path('models/asr').glob('*/model.int8.onnx'))
r=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(p),tokens=str(p.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
out={}
for label,_,_ in json.loads((d/'题本.json').read_text(encoding='utf8')):
 file=d/(label+'.wav')
 if not file.exists():continue
 with wave.open(str(file)) as w:sr=w.getframerate();x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
 s=r.create_stream();s.accept_waveform(sr,x);r.decode_stream(s);out[label]=s.result.text
print(out)
(d/'第二识别器.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')

