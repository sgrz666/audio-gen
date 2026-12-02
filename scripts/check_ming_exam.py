from pathlib import Path
import json,sys,wave
from difflib import SequenceMatcher
from faster_whisper import WhisperModel
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
from scipy.signal import resample_poly
d=Path('app/examples/ming_abc')
p=next(Path('models/asr').glob('*/model.int8.onnx'))
sense=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(p),tokens=str(p.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
p=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
wh=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
sp=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model='models/speaker/eres2net_base.onnx',num_threads=2,provider='cpu'))
def audio(path):
 with wave.open(str(path)) as f:return f.getframerate(),np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768
def vector(sr,x):
 g=np.gcd(sr,16000);y=resample_poly(x,16000//g,sr//g);s=sp.create_stream();s.accept_waveform(16000,y);s.input_finished();v=np.array(sp.compute(s));return v/np.linalg.norm(v)
refs=np.stack([vector(*audio(Path('research/public_hsk')/f'voice_{n}.wav')) for n in (1,2,3)])
clean=lambda t: ''.join(c for c in t if c.isalnum())
rows=[]
for name in ['提示','改句','C长段']:
 path=d/(name+'.wav');info=json.loads(path.with_suffix('.json').read_text(encoding='utf8'));sr,x=audio(path)
 stream=sense.create_stream();stream.accept_waveform(sr,x);sense.decode_stream(stream)
 seg,_=wh.transcribe(str(path),language='zh',beam_size=3,condition_on_previous_text=False,initial_prompt='以下是普通话听力材料。请用简体中文记录。')
 r={'name':name,'source':info,'seconds':round(len(x)/sr,2),'nearest':'ABC'[(refs@vector(sr,x)).argmax()]}
 for model,trans in [('SenseVoice',stream.result.text),('Whisper',''.join(s.text for s in seg))]:
  a=clean(info['text']);b=clean(trans);r[model]=trans;r[model+'差异']=[(op,a[i:j],b[k:l]) for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
 print(name,r['nearest'],r['seconds'],r['SenseVoice差异'],r['Whisper差异'],flush=True)
 rows.append(r)
(d/'新生成片段质检.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
