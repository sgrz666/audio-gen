"""Independent CPU ASR screening of source corpus; no automatic transcript approval."""
import argparse,ctypes,hashlib,json,os,sys,time,traceback,wave
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'.local_packages'))
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--shards',type=int,default=4);args=parser.parse_args()
dll_dir=os.add_dll_directory(str(R/'.local_packages/onnxruntime/capi'));dll=ctypes.WinDLL(str(R/'.local_packages/onnxruntime/capi/onnxruntime.dll'))
import numpy as np,sherpa_onnx
I=R/'audit/emotion_inputs';O=R/'audit/corpus_asr';O.mkdir(exist_ok=True);M=R/'models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
model=M/'model.int8.onnx';tokens=M/'tokens.txt'
config={'engine':'sherpa_onnx','version':sherpa_onnx.__version__,'provider':'cpu','threads_per_process':1,'shards':args.shards,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'tokens_sha256':hashlib.sha256(tokens.read_bytes()).hexdigest(),'use_itn':False,'language':'zh','scope':'Unverified ASR candidate, never replace source transcript automatically.'}
(O/f'config_{args.shard}.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
rows=[json.loads(x) for x in (I/'manifest.jsonl').read_text(encoding='utf-8').splitlines()];source={x['sample_id']:x for x in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
rows=[x for x in rows if int(hashlib.sha256(x['sample_id'].encode()).hexdigest(),16)%args.shards==args.shard]
out=O/f'transcripts_{args.shard}.jsonl';done=set();cache={}
if out.exists():
 for x in map(json.loads,out.read_text(encoding='utf-8').splitlines()):
  done.add(x['sample_id'])
  if x['status']=='transcribed_unverified':cache[x['input_sha256']]=x
recog=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(tokens),num_threads=1,provider='cpu',language='zh',use_itn=False)
start=time.perf_counter();new=0;fail=0
for row in rows:
 if row['sample_id'] in done:continue
 t=time.perf_counter();record={'sample_id':row['sample_id'],'input_sha256':row['input_sha256'],'source_text':source[row['sample_id']]['text'],'status':'pending','human_review':'pending'}
 try:
  p=I/row['audio'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['input_sha256']
  if row['input_sha256'] in cache:record.update(asr_text=cache[row['input_sha256']]['asr_text'],reused_exact_audio_from=cache[row['input_sha256']]['sample_id'])
  else:
   with wave.open(str(p)) as w:
    assert w.getnchannels()==1 and w.getsampwidth()==2
    sr=w.getframerate();audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
   s=recog.create_stream();s.accept_waveform(sr,audio);recog.decode_stream(s);record['asr_text']=s.result.text
  record['status']='transcribed_unverified';cache[row['input_sha256']]=record
 except Exception:record.update(status='failed',error=traceback.format_exc());fail+=1
 record['elapsed_seconds']=time.perf_counter()-t
 with out.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
 new+=1;done.add(row['sample_id'])
 if new%50==0 or len(done)==len(rows):
  status={'shard':args.shard,'records':len(done),'planned':len(rows),'new_failures':fail,'elapsed_seconds':time.perf_counter()-start};(O/f'status_{args.shard}.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print(json.dumps(status),flush=True)
