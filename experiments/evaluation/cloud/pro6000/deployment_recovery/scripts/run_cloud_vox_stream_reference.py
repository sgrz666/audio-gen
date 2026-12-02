"""Streaming PCM arrival measurements; exclusive GPU, warmups separate."""
import hashlib,importlib.metadata,json,random,time
from pathlib import Path
import numpy as np,soundfile as sf,torch
from voxcpm import VoxCPM
root=Path('/root/autodl-tmp/hh2');out=root/'evaluation/monday/voxcpm2_stream_optimized_ref1';out.mkdir(exist_ok=True)
cases_path=root/'evaluation/monday/cases.jsonl';cases=list(map(json.loads,cases_path.read_text().splitlines()))
protocol=json.loads((root/'evaluation/monday/protocol.json').read_text())
assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==protocol['case_sha256']
ref=json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text())[0]
refpath=Path('/root/autodl-fs/hh2/references')/ref['audio'];assert hashlib.sha256(refpath.read_bytes()).hexdigest()==ref['sha256']
config={'reference':ref,'reference_boundary':'reference_wav_path passed on every request; package-internal behavior unchanged','model':'openbmb/VoxCPM2','voxcpm':importlib.metadata.version('voxcpm'),'torch':torch.__version__,'optimize':True,'load_denoiser':False,'cfg_value':2.0,'inference_timesteps':10,'warmups':3,'seeds':protocol['seeds'],'first_playable_buffer_seconds':0.1,'boundary':'In-process CPU PCM chunks; excludes network/player; background dependency downloads may contend for CPU/IO; diagnostic not production SLA','source':json.loads(Path('/root/autodl-fs/hh2/models/openbmb__VoxCPM2/hh2_source.json').read_text()),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(out/'config.json').write_text(json.dumps(config,indent=2))
start=time.perf_counter();model=VoxCPM.from_pretrained('/root/autodl-fs/hh2/models/openbmb__VoxCPM2',load_denoiser=False,local_files_only=True,optimize=True,device='cuda');torch.cuda.synchronize()
sr=model.tts_model.sample_rate
(out/'load.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'sample_rate':sr}))
def run(case,seed,phase):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();chunks=[];events=[];n=0;playable=None
    for chunk in model.generate_streaming(text=case['text'],reference_wav_path=str(refpath),cfg_value=2.0,inference_timesteps=10):
        a=np.asarray(chunk).reshape(-1)
        if not len(a):continue
        assert np.isfinite(a).all()
        elapsed=time.perf_counter()-start;n+=len(a);events.append({'arrival_seconds':elapsed,'samples':len(a),'cumulative_samples':n});chunks.append(a)
        if playable is None and n/sr>=0.1:playable=elapsed
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert chunks
    audio=np.concatenate(chunks);name=f'{phase}_{case["case_id"]}_seed{seed}.wav';sf.write(out/name,audio,sr,subtype='PCM_16')
    row={'case_id':case['case_id'],'seed':seed,'phase':phase,'runtime_status':'generated','audio':name,'duration_s':len(audio)/sr,'generation_seconds':elapsed,'first_pcm_seconds':events[0]['arrival_seconds'],'first_100ms_pcm_seconds':playable,'peak_cuda_bytes':torch.cuda.max_memory_allocated(),'chunk_events':events,'audio_sha256':hashlib.sha256((out/name).read_bytes()).hexdigest()}
    with (out/'stream_attempts.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k!='chunk_events'}),flush=True)
assert not (out/'stream_attempts.jsonl').exists(), 'Preserve previous measurements; do not overwrite'
for i in range(3):run(cases[0],100+i,'cold_and_warmup')
for case in cases:
    for seed in protocol['seeds']:run(case,seed,'warm_measurement')
