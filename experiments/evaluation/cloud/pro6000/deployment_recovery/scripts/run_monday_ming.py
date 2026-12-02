"""Frozen Ming native-voice diagnostic. Keep every API attempt, including failures."""
import hashlib,json,random,sys,time,traceback,platform,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'evaluation/monday/ming05'
sys.path.insert(0,str(R/'external/Ming-3.0-tts'))
import numpy as np
import torch
import soundfile as sf
import transformers
from ming_tts import MingTTS
p=json.loads((O/'protocol.json').read_text(encoding='utf-8'));raw=(O.parent/'cases.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==p['case_sha256']
assert (O/'weight_verification.json').exists(),'Official weight checksums required before inference'
checks=json.loads((O/'weight_verification.json').read_text())
assert {r['file'] for r in checks if r['verified']}=={'model.safetensors','campplus.onnx'}
def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
for item in checks:
    path=R/'models/Ming-3.0-tts-0.5b'/item['file']
    assert path.stat().st_size==item['bytes'] and file_hash(path)==item['sha256'],'Weight verification failed'
for item in json.loads((O/'tokenizer_files.json').read_text()):
    assert file_hash(R/'models/Ming-3.0-tts-0.5b'/item['file'])==item['local_sha256'],'Tokenizer/config changed'
source=json.loads((O/'source.json').read_text(encoding='utf-8'))
assert subprocess.check_output(['git','-C',str(R/'external/Ming-3.0-tts'),'rev-parse','HEAD'],text=True).strip()==source['code_revision']
config={'protocol_sha256':hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest(),'source':json.loads((O/'source.json').read_text(encoding='utf-8')),'torch':torch.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0)}
cf=O/'config.json'
if cf.exists():assert json.loads(cf.read_text(encoding='utf-8'))==config
else:cf.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
records=O/'attempts.jsonl';done=set()
if records.exists():done={(r['case_id'],r['seed']) for r in map(json.loads,records.read_text(encoding='utf-8').splitlines())}
try:
    started=time.perf_counter();model=MingTTS(str(R/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False)
    (O/'load.json').write_text(json.dumps({'seconds':time.perf_counter()-started,'sample_rate':model.sample_rate}),encoding='utf-8')
except Exception:
    (O/'load_failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
for case in map(json.loads,raw.decode('utf-8').splitlines()):
    for seed in p['seeds']:
        if (case['case_id'],seed) in done:continue
        r={'case_id':case['case_id'],'text':case['text'],'category':case['category'],'seed':seed,'quality_review_status':'pending','audio':f'{case["case_id"]}_seed{seed}.wav'}
        torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        try:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            wav=model.synthesize(text=case['text'],**{k:p[k] for k in ['task','controls','use_zero_spk_emb','raw_text','trim_silence','cfg','sigma','temperature','max_decode_steps']})
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
            assert wav.ndim==2 and wav.shape[0]==1,'Unexpected output shape'
            x=wav.detach().float().cpu().numpy()[0];assert x.size and np.isfinite(x).all()
            sf.write(O/r['audio'],x,model.sample_rate,subtype='PCM_16')
            r.update(runtime_status='generated',generation_seconds=elapsed,duration_s=len(x)/model.sample_rate,peak_absolute=float(np.abs(x).max()),peak_cuda_bytes=torch.cuda.max_memory_allocated(),audio_sha256=hashlib.sha256((O/r['audio']).read_bytes()).hexdigest())
        except Exception:r.update(runtime_status='failed',elapsed_seconds=time.perf_counter()-started,error=traceback.format_exc())
        with records.open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        print(json.dumps(r,ensure_ascii=True),flush=True)
