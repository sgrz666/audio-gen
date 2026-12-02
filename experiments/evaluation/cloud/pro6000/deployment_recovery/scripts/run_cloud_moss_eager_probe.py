"""Streaming PCM arrival measurements; exclusive GPU, warmups separate."""
import hashlib,importlib.metadata,json,random,time
from pathlib import Path
import numpy as np,soundfile as sf,torch
import sys
sys.path.insert(0,'/root/autodl-tmp/hh2/external/MOSS-TTS')
sys.path.insert(0,'/root/autodl-tmp/hh2/external/MOSS-TTS/moss_tts_realtime')
from headless_moss_stream import StreamingTTSDemo,BackendPaths,GenerationConfig,StreamingConfig,StreamingRequest
from headless_moss_stream import MossTTSRealtimeInference
_original_init=MossTTSRealtimeInference.__init__
def _eager_init(self,*args,**kwargs):
    _original_init(self,*args,**kwargs)
    self._should_compile_local_transformer=False
MossTTSRealtimeInference.__init__=_eager_init
torch.set_grad_enabled(False)
root=Path('/root/autodl-tmp/hh2');out=root/'evaluation/monday/moss_realtime_eager_probe';out.mkdir(exist_ok=True)
cases_path=root/'evaluation/monday/cases.jsonl';cases=list(map(json.loads,cases_path.read_text().splitlines()))
protocol=json.loads((root/'evaluation/monday/protocol.json').read_text())
assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==protocol['case_sha256']
weights=Path('/root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-TTS-Realtime')
codec=weights.parent/'OpenMOSS-Team__MOSS-Audio-Tokenizer'
assert (weights/'hh2_verified.json').exists() and (codec/'hh2_verified.json').exists()
backend=BackendPaths(model_path=str(weights),tokenizer_path=str(weights),codec_model_path=str(codec),device_str='cuda:0',attn_impl='sdpa')
streaming=StreamingConfig(text_chunk_tokens=1,input_delay=0,decode_chunk_frames=2,decode_overlap_frames=0,chunk_duration=8,prebuffer_seconds=0,buffer_threshold_seconds=0)
from dataclasses import asdict
config={'model':'MOSS-TTS-Realtime','torch':torch.__version__,'attention':'sdpa','warmups':3,'purpose':'Small eager ablation after confirmed Dynamo recompile stalls; D001,D011,D051 seed17 twice; no quality claim','compile_local_transformer':False,'seeds':protocol['seeds'],'reference':None,'streaming':asdict(streaming),'user_text':'请朗读。','first_playable_buffer_seconds':0.1,'boundary':'In-process CPU PCM chunks; complete target text available at request start, fed one token at a time with no delay; excludes network/player; no playback throttling; concurrent CPU/IO downloads; diagnostic not production SLA','source':json.loads((weights/'hh2_source.json').read_text()),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(out/'config.json').write_text(json.dumps(config,indent=2))
start=time.perf_counter();model=StreamingTTSDemo();model.get_or_load_backend(backend);torch.cuda.synchronize();sr=24000
(out/'load.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'sample_rate':sr}))

def run(case,seed,phase):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();chunks=[];events=[];n=0;playable=None
    generation=GenerationConfig(temperature=0.8,top_p=0.6,top_k=30,repetition_penalty=1.1,repetition_window=50,do_sample=True,max_length=5000,seed=seed)
    request=StreamingRequest(user_text='请朗读。',assistant_text=case['text'],prompt_audio=None,user_audio=None,use_default_prompt=False,use_default_user=False,generation=generation,streaming=streaming,backend=backend)
    for event in model.run_stream(request):
        if event.audio is None: continue
        event_sr,chunk=event.audio;assert event_sr==sr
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
for pass_id in (1,2):
    for case in cases:
        if case['case_id'] in ('D001','D011','D051'):run(case,17,'eager_probe_pass'+str(pass_id))
