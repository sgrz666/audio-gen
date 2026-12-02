"""Local CPU content screening; raw ASR is not human ground truth."""
import argparse,ctypes,hashlib,json,os,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1]
pkg=R/'.local_packages';sys.path.insert(0,str(pkg))
dll_dir=os.add_dll_directory(str(pkg/'onnxruntime/capi'))
ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'))
import sherpa_onnx
import wave
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--model-dir',required=True);parser.add_argument('--run-dir',default='evaluation/monday/voxcpm2')
args=parser.parse_args();M=Path(args.model_dir).resolve();O=(R/args.run_dir).resolve();assert O.is_relative_to(R)
model=M/'model.int8.onnx';tokens=M/'tokens.txt'
assert model.is_file() and tokens.is_file()
config={'engine':'sherpa_onnx','version':sherpa_onnx.__version__,'provider':'cpu','num_threads':1,'stereo_preprocessing':'arithmetic mean for ASR only; original WAV unchanged','language':'zh','use_itn':False,
        'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'tokens_sha256':hashlib.sha256(tokens.read_bytes()).hexdigest(),
        'scope':'Unverified machine transcript. No CER until spoken references and normalization rules are reviewed.'}
cf=O/'asr_config.json'
if cf.exists():assert json.loads(cf.read_text(encoding='utf-8'))==config
else:cf.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
out=O/'asr_transcripts.jsonl';done=set()
if out.exists():
    done={r['audio_sha256'] for r in map(json.loads,out.read_text(encoding='utf-8').splitlines())}
recognizer=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(tokens),num_threads=1,provider='cpu',language='zh',use_itn=False)
for row in map(json.loads,(O/'attempts.jsonl').read_text(encoding='utf-8').splitlines()):
    if row['runtime_status']!='generated' or row['audio_sha256'] in done:continue
    p=O/row['audio'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['audio_sha256']
    record={k:row[k] for k in ['case_id','seed','audio','audio_sha256','text']};started=time.perf_counter()
    try:
        with wave.open(str(p)) as w:
            assert w.getnchannels() in (1,2) and w.getsampwidth()==2
            channels=w.getnchannels()
            sr=w.getframerate();audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
        if channels==2:audio=audio.reshape(-1,2).mean(axis=1)
        stream=recognizer.create_stream();stream.accept_waveform(sr,audio);recognizer.decode_stream(stream)
        record.update(status='transcribed_unverified',asr_text=stream.result.text,seconds=time.perf_counter()-started)
    except Exception:record.update(status='failed',error=traceback.format_exc(),seconds=time.perf_counter()-started)
    with out.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(json.dumps(record,ensure_ascii=True),flush=True)
