"""Frozen development batch; preserve every attempt and distinguish runtime from quality."""
import hashlib,importlib.metadata,json,platform,time,traceback,random
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'external/Qwen3-TTS'))
from qwen_tts import Qwen3TTSModel
R=Path(__file__).resolve().parents[1];P=R/'evaluation/expanded_20261113';O=P/('qwen17_base_ref_'+sys.argv[1]);O.mkdir(exist_ok=True)
refs=json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text()); ref=refs[int(sys.argv[1])-1]; ref_path=Path('/root/autodl-fs/hh2/references')/ref['audio']; assert hashlib.sha256(ref_path.read_bytes()).hexdigest()==ref['sha256']
protocol=json.loads((P/'protocol.json').read_text(encoding='utf-8'));raw=(P/'cases.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==protocol['case_sha256']
cases=[json.loads(s) for s in raw.decode('utf-8').splitlines()]
weights=Path('/root/autodl-fs/hh2/models/Qwen__Qwen3-TTS-12Hz-1.7B-Base')
assert (weights/'hh2_verified.json').exists()
config={'model_source':json.loads((weights/'hh2_source.json').read_text()),'reference':ref,'condition':'Base voice cloning; fixed development reference, identity and transcript unverified','attention_backend':'sdpa','dtype':'bfloat16','non_streaming_mode':True,'x_vector_only_mode':False,'generation':'pinned model defaults','language':'Chinese','torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest()}

cf=O/'config.json'
config['seed_method']='random.seed + numpy.random.seed + torch.manual_seed + torch.cuda.manual_seed_all'
if cf.exists():assert json.loads(cf.read_text(encoding='utf-8'))==config,'Config changed: preserve existing run separately'
else:cf.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
records=O/'attempts.jsonl';done=set()
if records.exists():
    for line in records.read_text(encoding='utf-8').splitlines():
        r=json.loads(line);done.add((r['case_id'],r['seed']))
try:
    started=time.perf_counter()
    model=Qwen3TTSModel.from_pretrained(str(weights),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    (O/'load.json').write_text(json.dumps({'load_seconds':time.perf_counter()-started}),encoding='utf-8')
except Exception:
    (O/'load_failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
for case in cases:
    for seed in protocol['seeds']:
        if (case['case_id'],seed) in done:continue
        name=f'{case["case_id"]}_seed{seed}.wav';rec={'case_id':case['case_id'],'category':case['category'],'text':case['text'],'seed':seed,'quality_review_status':'pending','audio':name}
        torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        try:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            wavs,sample_rate=model.generate_voice_clone(text=case['text'],language='Chinese',ref_audio=str(ref_path),ref_text=ref['text'],x_vector_only_mode=False,non_streaming_mode=True)
            wav=np.asarray(wavs[0],dtype=np.float32).reshape(-1)
            torch.cuda.synchronize();rec['generation_seconds']=time.perf_counter()-started
            assert wav.size>0 and np.isfinite(wav).all(),'Empty or nonfinite output'
            sf.write(str(O/name),wav,sample_rate,subtype='PCM_16')
            rec.update(runtime_status='generated',duration_s=len(wav)/sample_rate,peak_absolute=float(np.abs(wav).max()),audio_sha256=hashlib.sha256((O/name).read_bytes()).hexdigest(),peak_cuda_bytes=torch.cuda.max_memory_allocated())
        except Exception:
            rec.update(runtime_status='failed',elapsed_seconds=time.perf_counter()-started,error=traceback.format_exc())
        with records.open('a',encoding='utf-8') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush()
        print(json.dumps({k:v for k,v in rec.items() if k not in ['error','text']},ensure_ascii=False),flush=True)

        if rec['runtime_status']=='failed': raise RuntimeError('Stopped after first failed sample; see attempts.jsonl')
