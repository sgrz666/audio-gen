"""Official MOSS Local v1.5 streaming, fixed reference1, CPU PCM arrival timing."""
import os,sys,json,hashlib,time,random,traceback
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np,soundfile as sf,torch
root=Path('/root/autodl-tmp/hh2');source=root/'external/MOSS-TTS/moss_tts_local_v1.5/streaming.py'
sys.path.insert(0,str(source.parent));from streaming import load_runtime,StreamingRequest,synthesize_stream
out=root/'evaluation/monday/moss4_stream_ref1';out.mkdir(exist_ok=True)
assert not (out/'stream_attempts.jsonl').exists(),'Preserve existing results'
torch.set_grad_enabled(False);torch.backends.cuda.enable_cudnn_sdp(False)
protocol=json.loads((root/'evaluation/monday/protocol.json').read_text());raw=(root/'evaluation/monday/cases.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==protocol['case_sha256'];cases=list(map(json.loads,raw.decode().splitlines()))
shared=Path('/root/autodl-fs/hh2');ref=json.loads((shared/'references/cloud_reference_manifest.json').read_text())[0];refpath=shared/'references'/ref['audio'];assert hashlib.sha256(refpath.read_bytes()).hexdigest()==ref['sha256']
weights=shared/'models/OpenMOSS-Team__MOSS-TTS-Local-Transformer-v1.5';codec=shared/'models/OpenMOSS-Team__MOSS-Audio-Tokenizer-v2'
config={'reference':ref,'model_source':json.loads((weights/'hh2_source.json').read_text()),'template_source':json.loads((weights/'hh2_template_receipt.json').read_text()),'official_streaming_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'attention':'sdpa; cudnn_sdp disabled','tts_dtype':'bfloat16','codec_weight_dtype':'fp32','codec_compute_dtype':'bf16','generation':{'temperature':1.7,'top_p':0.8,'top_k':25,'repetition_penalty':1.0,'codec_chunk_frames':0,'max_new_frames':4096},'boundary':'CPU PCM arrival including reference preprocessing; excludes network/player; official final artifact writes included in total; warmups separate','warmups':3}
(out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
try:
 start=time.perf_counter();runtime=load_runtime(model_dir=weights,codec_dir=codec,tts_device='cuda:0',codec_device='cuda:0',attn_implementation='sdpa',warmup=False);torch.cuda.synchronize();(out/'load.json').write_text(json.dumps({'seconds':time.perf_counter()-start}))
except Exception:
 (out/'load_failure.txt').write_text(traceback.format_exc());raise

def run(case,seed,phase):
 row={'case_id':case['case_id'],'seed':seed,'phase':phase,'quality_review_status':'pending'}
 try:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  request=StreamingRequest(text=case['text'],mode='voice_clone',prompt_audio_path=str(refpath),language='Chinese',seed=seed,**config['generation'])
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();chunks=[];events=[];n=0;playable=None
  for event in synthesize_stream(runtime,request,output_dir=out/'official'):
   if event.type!='audio':continue
   a=event.data['waveform'].detach().float().cpu().numpy()
   if a.ndim==1:a=a[None,:]
   assert a.ndim==2 and np.isfinite(a).all()
   if a.shape[-1]==0:continue
   elapsed=time.perf_counter()-start;sr=int(event.data['sample_rate']);n+=a.shape[-1];chunks.append(a);events.append({'arrival_seconds':elapsed,'samples':a.shape[-1],'cumulative_samples':n})
   if playable is None and n/sr>=0.1:playable=elapsed
  torch.cuda.synchronize();elapsed=time.perf_counter()-start;assert chunks
  audio=np.concatenate(chunks,axis=-1);name=f'{phase}_{case["case_id"]}_seed{seed}.wav';sf.write(out/name,audio.T,sr,subtype='PCM_16')
  row.update(runtime_status='generated',audio=name,channels=audio.shape[0],duration_s=audio.shape[-1]/sr,generation_seconds=elapsed,first_pcm_seconds=events[0]['arrival_seconds'],first_100ms_pcm_seconds=playable,peak_cuda_bytes=torch.cuda.max_memory_allocated(),chunk_events=events,audio_sha256=hashlib.sha256((out/name).read_bytes()).hexdigest())
 except Exception:row.update(runtime_status='failed',error=traceback.format_exc())
 with (out/'stream_attempts.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print(json.dumps({k:v for k,v in row.items() if k!='chunk_events'}),flush=True)
 if row['runtime_status']=='failed':raise RuntimeError('Stopped on first streaming failure')
for i in range(3):run(cases[0],100+i,'cold_and_warmup')
for case in cases:
 for seed in protocol['seeds']:run(case,seed,'warm_measurement')
