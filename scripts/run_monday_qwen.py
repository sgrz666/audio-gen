"""Run the frozen Qwen native-voice diagnostic, preserving every attempt."""
import hashlib,json,random,subprocess,time,traceback,platform
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import transformers
from qwen_tts import Qwen3TTSModel

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evaluation/monday/qwen17'
MODEL=ROOT/'models/Qwen3-TTS-12Hz-1.7B-CustomVoice'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
source=json.loads((OUT/'source.json').read_text(encoding='utf-8'))
assert digest(OUT.parent/'cases.jsonl')==protocol['case_sha256']
assert subprocess.check_output(['git','-C',str(ROOT/'external/Qwen3-TTS'),'rev-parse','HEAD'],text=True).strip()==source['code_revision']
assert not subprocess.check_output(['git','-C',str(ROOT/'external/Qwen3-TTS'),'status','--porcelain','--untracked-files=no'],text=True).strip()
weights=json.loads((OUT/'weight_verification.json').read_text())
assert {x['file'] for x in weights if x['verified']}=={'model.safetensors','speech_tokenizer/model.safetensors'}
for item in weights:assert digest(MODEL/item['file'])==item['sha256']
for item in json.loads((OUT/'tokenizer_files.json').read_text()):assert digest(MODEL/item['file'])==item['local_sha256']
config={'protocol_sha256':digest(OUT/'protocol.json'),'runner_sha256':digest(Path(__file__)),'source':source,'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0)}
path=OUT/'config.json'
if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==config
else:path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
records=OUT/'attempts.jsonl';done=set()
if records.exists():done={(x['case_id'],x['seed']) for x in map(json.loads,records.read_text(encoding='utf-8').splitlines())}
try:
    start=time.perf_counter()
    model=Qwen3TTSModel.from_pretrained(str(MODEL),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    torch.cuda.synchronize();load={'seconds':time.perf_counter()-start,'sample_rate':None}
    (OUT/'load.json').write_text(json.dumps(load),encoding='utf-8')
    assert protocol['speaker'].lower() in [s.lower() for s in model.get_supported_speakers()]
except Exception:
    (OUT/'load_failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
for case in map(json.loads,(OUT.parent/'cases.jsonl').read_text(encoding='utf-8').splitlines()):
    for seed in protocol['seeds']:
        if (case['case_id'],seed) in done:continue
        row={k:case[k] for k in ['case_id','text','category']}
        row.update(seed=seed,audio=f'{case["case_id"]}_seed{seed}.wav',quality_review_status='pending')
        row['gpu_before_call']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits','--id=0'],text=True).strip()
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:
            wavs,sr=model.generate_custom_voice(text=case['text'],speaker=protocol['speaker'],language=protocol['language'],instruct=protocol['instruct'],non_streaming_mode=True,**protocol['generation'])
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            assert len(wavs)==1
            x=np.asarray(wavs[0]);assert x.ndim==1 and x.size and np.isfinite(x).all()
            if load['sample_rate'] is None:
                load['sample_rate']=sr;(OUT/'load.json').write_text(json.dumps(load),encoding='utf-8')
            assert sr==load['sample_rate']
            sf.write(OUT/row['audio'],x,sr,subtype='PCM_16')
            row.update(runtime_status='generated',generation_seconds=elapsed,duration_s=len(x)/sr,peak_absolute=float(np.abs(x).max()),peak_cuda_bytes=torch.cuda.max_memory_allocated(),audio_sha256=digest(OUT/row['audio']))
            row['gpu_after_call']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits','--id=0'],text=True).strip()
        except Exception:row.update(runtime_status='failed',elapsed_seconds=time.perf_counter()-start,error=traceback.format_exc())
        with records.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=True),flush=True)
