import hashlib,json,random,sys,time,traceback,gc
from pathlib import Path
import numpy as np,soundfile as sf,torch
R=Path('/root/autodl-tmp/hh2');P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');E=P/'evaluation';model_name,c,state=sys.argv[1:4];assert state in ['base','adapted'];protocol=json.loads((P/'protocol.json').read_text());ep=json.loads((E/'protocol.json').read_text());cases_path=E/f'cluster_{c}_cases.jsonl';assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==ep['clusters'][c]['sha256'];cases=list(map(json.loads,cases_path.read_text().splitlines()));ref=protocol['clusters'][c]['reference'];O=Path('/root/autodl-fs/hh2/results/adaptation_evaluation')/model_name/f'cluster_{c}'/state;O.mkdir(parents=True,exist_ok=True)
trained=Path('/root/autodl-fs/hh2/results/experimental_adaptation')/model_name/f'cluster_{c}';config={'model':model_name,'cluster':c,'state':state,'reference':ref,'evaluation_protocol_sha256':hashlib.sha256((E/'protocol.json').read_bytes()).hexdigest(),'runtime_scope':'shared GPU; not isolated latency','seed_method':'python numpy torch cuda','postprocessing':'none'}
if model_name=='voxcpm2':
 from voxcpm import VoxCPM
 from voxcpm.model.voxcpm2 import LoRAConfig
 from safetensors.torch import load_file
 kwargs={}
 if state=='adapted':
  report=json.loads((trained/'report.json').read_text());assert report['status']=='completed';checkpoint=Path(report['selected_checkpoint']);cfg=json.loads((checkpoint/'lora_config.json').read_text())['lora_config'];kwargs['lora_config']=LoRAConfig(**cfg);config['selected_checkpoint']=str(checkpoint)
 engine=VoxCPM.from_pretrained(str(R/'models/VoxCPM2-training-cache'),load_denoiser=False,local_files_only=True,optimize=False,device='cuda',**kwargs)
 if state=='adapted':
  loaded,skipped=engine.load_lora(str(checkpoint));assert loaded and not skipped
  actual=engine.tts_model.state_dict();saved=load_file(str(checkpoint/'lora_weights.safetensors'))
  for k,t in saved.items():assert torch.equal(actual[k].cpu(),t.to(actual[k].dtype))
  config['adapter_tensors_verified']=len(saved)
 sample_rate=engine.tts_model.sample_rate;refpath=R/'data/experimental_adaptation/audio'/(ref['sample_id']+'.wav');assert hashlib.sha256(refpath.read_bytes()).hexdigest()==ref['input_sha256']
 def generate(text):return engine.generate(text=text,reference_wav_path=str(refpath),cfg_value=2.,inference_timesteps=10)
elif model_name=='ming05':
 sys.path.insert(0,str(R/'external/Ming-3.0-tts'))
 from ming_tts import MingTTS
 engine=MingTTS(str(R/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False)
 if state=='adapted':
  from sft.model import configure_training
  from sft.checkpoint import restore_parameters
  saved=torch.load(trained/'best.pt',map_location='cpu',weights_only=False);engine.model.float();engine.model.audio.requires_grad_(False);configure_training(engine.model,saved['config']);restore_parameters(engine.model,saved['trainable']);actual=dict(engine.model.named_parameters())
  for k,t in saved['trainable'].items():assert torch.equal(actual[k].detach().cpu(),t)
  config['adapter_tensors_verified']=len(saved['trainable']);config['selected']=json.loads((trained/'selected.json').read_text());engine.model.model=engine.model.model.merge_and_unload();engine.model.eval().to(dtype=torch.bfloat16);engine.model.model.config.use_cache=True;del saved,actual;gc.collect()
 sample_rate=engine.sample_rate;refpath=R/'data/experimental_adaptation_native/audio'/(ref['sample_id']+'.wav')
 def generate(text):return engine.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=str(refpath),prompt_text=ref['text'],use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000).detach().float().cpu().numpy().reshape(-1)
elif model_name=='qwen17':
 sys.path.insert(0,str(R/'external/Qwen3-TTS'))
 from qwen_tts import Qwen3TTSModel
 weights=Path('/root/autodl-fs/hh2/models/Qwen__Qwen3-TTS-12Hz-1.7B-Base') if state=='base' else trained/'best'
 engine=Qwen3TTSModel.from_pretrained(str(weights),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
 refpath=Path('/root/autodl-fs/hh2/data/qwen_adaptation')/f'reference_{c}_24k.wav';sample_rate=24000
 config['conditioning']='Fixed training reference speaker embedding: Base x-vector-only versus adapted custom-voice ID. Acoustic prompt tokens absent in both.'
 def generate(text):
  if state=='base':waves,sr=engine.generate_voice_clone(text=text,language='Chinese',ref_audio=str(refpath),x_vector_only_mode=True,non_streaming_mode=True)
  else:waves,sr=engine.generate_custom_voice(text=text,language='Chinese',speaker=f'candidate_cluster_{c}',non_streaming_mode=True)
  assert sr==sample_rate;return waves[0]
elif model_name=='audio8':
 from transformers import AutoModel,AutoProcessor
 base=Path('/root/autodl-fs/hh2/models/Edge0__Audio8-TTS-Realistic-Air');weights=base if state=='base' else trained/'model'
 if state=='adapted' and not (weights/'codec.pth').exists():(weights/'codec.pth').symlink_to(base/'codec.pth')
 processor=AutoProcessor.from_pretrained(str(weights),trust_remote_code=True);engine=AutoModel.from_pretrained(str(weights),trust_remote_code=True,dtype=torch.bfloat16).eval().to('cuda');sample_rate=int(engine.config.codec_sample_rate);refpath=R/'data/experimental_adaptation_native/audio'/(ref['sample_id']+'.wav')
 config['decoding']={'max_new_tokens':1024,'temperature':.8,'top_p':.95,'top_k':50,'do_sample':True,'retry':False}
 def generate(text):
  inputs=processor(text=[text],reference_audio=[str(refpath)],reference_text=[ref['text']],return_tensors='pt');inputs={k:v.to('cuda') for k,v in inputs.items()};generator=torch.Generator(device='cuda').manual_seed(seed)
  output=engine.generate(**inputs,**{k:v for k,v in config['decoding'].items() if k!='retry'},generator=generator,return_dict_in_generate=True);waves,lengths=engine.decode_audio(output.codes);config['last_generation_finished']=bool(output.finished[0]);return waves[0,:int(lengths[0])].float().cpu().numpy()
else:raise ValueError(model_name)
(O/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2));attempts=O/'attempts.jsonl';done=set()
if attempts.exists():
 for row in map(json.loads,attempts.read_text().splitlines()):
  if row['runtime_status']=='generated' and (O/row['audio']).exists():done.add((row['case_id'],row['seed']))
for case in cases:
 for seed in ep['seeds']:
  if (case['case_id'],seed) in done:continue
  row=dict(case,seed=seed,audio=f"{case['case_id']}_seed{seed}.wav",quality_approved=False)
  try:
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.synchronize();start=time.perf_counter()
   with torch.inference_mode():wav=np.asarray(generate(case['text']),dtype=np.float32).reshape(-1)
   torch.cuda.synchronize();elapsed=time.perf_counter()-start;assert len(wav)>0 and np.isfinite(wav).all();sf.write(O/row['audio'],wav,sample_rate,subtype='PCM_16');row.update(runtime_status='generated',duration_s=len(wav)/sample_rate,generation_seconds=elapsed,audio_sha256=hashlib.sha256((O/row['audio']).read_bytes()).hexdigest(),peak_absolute=float(np.abs(wav).max()))
   if model_name=='audio8':row['natural_eos']=config['last_generation_finished']
  except Exception:row.update(runtime_status='failed',error=traceback.format_exc())
  with attempts.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
  print(json.dumps({k:v for k,v in row.items() if k not in ['text','error']},ensure_ascii=False),flush=True)
  if row['runtime_status']=='failed':raise RuntimeError(row['error'])
(O/'completed.json').write_text(json.dumps({'status':'completed','planned':len(cases)*len(ep['seeds']),'human_review_pending':True}))
