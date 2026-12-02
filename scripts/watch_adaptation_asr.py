import ctypes,hashlib,json,os,sys,time,traceback,wave,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'.local_packages'));dll_dir=os.add_dll_directory(str(R/'.local_packages/onnxruntime/capi'));dll=ctypes.WinDLL(str(R/'.local_packages/onnxruntime/capi/onnxruntime.dll'))
import numpy as np,sherpa_onnx
shard=int(sys.argv[1]);O=R/'evaluation/cloud/pro6000/adaptation_evaluation';M=R/'models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17';model=M/'model.int8.onnx';tokens=M/'tokens.txt';out=O/f'asr_shard_{shard}.jsonl';done=set()
if out.exists():done={r['path']+'|'+r['audio_sha256'] for r in map(json.loads,out.read_text(encoding='utf8').splitlines())}
(O/f'asr_config_{shard}.json').write_text(json.dumps({'engine':'sherpa_onnx','version':sherpa_onnx.__version__,'provider':'cpu','threads':1,'shards':2,'language':'zh','use_itn':False,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'tokens_sha256':hashlib.sha256(tokens.read_bytes()).hexdigest(),'scope':'Unverified machine screening, not word/tone ground truth'},indent=2))
recognizer=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(tokens),num_threads=1,provider='cpu',language='zh',use_itn=False)
while datetime.datetime.now()<datetime.datetime(2026,11,14,12,30):
 for path in O.glob('*/cluster_*/*/attempts.jsonl'):
  for line in path.read_text(encoding='utf8').splitlines():
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   audio=path.parent/r['audio'];relative=audio.relative_to(O).as_posix();key=relative+'|'+r['audio_sha256']
   if key in done or int(hashlib.sha256(relative.encode()).hexdigest(),16)%2!=shard or not audio.exists():continue
   row={k:r[k] for k in ['case_id','text','seed','audio_sha256','category']};row['path']=relative
   try:
    assert hashlib.sha256(audio.read_bytes()).hexdigest()==r['audio_sha256']
    with wave.open(str(audio)) as w:
     assert w.getsampwidth()==2;sr=w.getframerate();channels=w.getnchannels();samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
    if channels>1:samples=samples.reshape(-1,channels).mean(axis=1)
    stream=recognizer.create_stream();stream.accept_waveform(sr,samples);recognizer.decode_stream(stream);row.update(status='transcribed_unverified',asr_text=stream.result.text)
   except Exception:row.update(status='failed',error=traceback.format_exc())
   with out.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
   done.add(key)
 print('ASR',shard,len(done),flush=True);time.sleep(60)
