"""Frozen native-voice diagnostic; preserve failures and stop on first API failure."""
import hashlib, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
root=Path(__file__).resolve().parents[1]
out=root/('evaluation/monday/ming_tiny_ref_'+sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
weights=Path('/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny')
assert (weights/'hh2_verified.json').is_file()
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tiny.api import MingTinyTTS
protocol=json.loads((root/'evaluation/monday/protocol.json').read_text())
cases_path=root/'evaluation/monday/cases.jsonl'
assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==protocol['case_sha256']
refs=json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text()); ref=refs[int(sys.argv[1])-1]; ref_path=Path('/root/autodl-fs/hh2/references')/ref['audio']; assert hashlib.sha256(ref_path.read_bytes()).hexdigest()==ref['sha256']
config={'reference':ref,'source':json.loads((weights/'hh2_source.json').read_text()),'torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'task':'seed','target_language':'Chinese','raw_text':True,'trim_silence':False,'text_normalization':False,'cfg_scale':2.0,'flow_steps':10,'sigma':0.25,'temperature':0.0,'max_decode_steps':1000,'dtype':'bf16','moe_backend':'auto','runtime_state_dtype':'auto','environment_boundary':'Blackwell torch2.8 CUDA12.8; differs from official torch2.7.1 CUDA11.8 reference','streaming':False,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
cf=out/'config.json'
if cf.exists(): assert json.loads(cf.read_text())==config
else: cf.write_text(json.dumps(config,ensure_ascii=False,indent=2))
try:
    start=time.perf_counter()
    model=MingTinyTTS.from_pretrained(str(weights),device='cuda:0',dtype='bf16',moe_backend='auto',runtime_state_dtype='auto',text_normalization=False)
    torch.cuda.synchronize()
    (out/'load.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'sample_rate':model.sample_rate}))
except Exception:
    (out/'load_failure.txt').write_text(traceback.format_exc());raise
records=out/'attempts.jsonl'
done={(r['case_id'],r['seed']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
for case in map(json.loads,cases_path.read_text().splitlines()):
    for seed in protocol['seeds']:
        if (case['case_id'],seed) in done: continue
        row={k:case[k] for k in ['case_id','text','category']}
        row.update(seed=seed,audio=f'{case["case_id"]}_seed{seed}.wav',quality_review_status='pending')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:
            with torch.inference_mode():
                result=model.generate(task='seed',text=case['text'],prompt_wav=str(ref_path),prompt_text=ref['text'],target_language='Chinese',seed=seed,raw_text=True,trim_silence=False,cfg_scale=2.0,flow_steps=10,sigma=0.25,temperature=0.0,max_decode_steps=1000)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            audio=result.waveform.detach().float().cpu().numpy().reshape(-1)
            assert audio.size and np.isfinite(audio).all()
            sf.write(out/row['audio'],audio,model.sample_rate,subtype='PCM_16')
            row.update(runtime_status='generated',generation_seconds=elapsed,duration_s=len(audio)/model.sample_rate,peak_absolute=float(np.abs(audio).max()),peak_cuda_bytes=torch.cuda.max_memory_allocated(),audio_sha256=hashlib.sha256((out/row['audio']).read_bytes()).hexdigest())
        except Exception:
            row.update(runtime_status='failed',elapsed_seconds=time.perf_counter()-start,error=traceback.format_exc())
        with records.open('a') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row),flush=True)
        if row['runtime_status']=='failed': raise RuntimeError('Stopped on first failure; inspect saved error before resuming')
