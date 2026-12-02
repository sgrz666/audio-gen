from pathlib import Path
import sys,json,os,hashlib,gc,torch
root=Path.cwd();sys.path.insert(0,str(root/'app'));import ming_segment as m
d=Path(__file__).resolve().parent; out=d/'ming_cpu';assets=json.loads((d/'Ming整卷清单.json').read_text(encoding='utf8'))['assets'];m.torchaudio.load=m.read_audio
for role in 'ABC':
 jobs=[(k,t) for k,(r,t) in assets.items() if r==role and not (out/(k+'.json')).exists()]
 if not jobs:continue
 model=m.MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False);m.apply_adapter(model.model,role);impl=sys.modules[type(model.model).__module__];impl.MAX_CACHE_LEN=768
 ref,tx=m.REFERENCES[role];rp=str(root/'audit/experimental_adaptation_native/audio'/(ref+'.wav'));orig=impl.tqdm
 for k,t in jobs:
  wav=out/(k+'.wav');rec=wav.with_suffix('.json')
  if rec.exists():continue
  steps={}
  def track(it,*args,**kwargs):
   steps['available']=len(it)
   for i,v in enumerate(it):steps['used']=i+1;yield v
  impl.tqdm=track
  with torch.inference_mode():
   torch.manual_seed(17);model.prepare_prompt(rp,True);torch.manual_seed(17);a=model.synthesize(task='TTS',text=t,language_id='Chinese',prompt_wav_path=rp,prompt_text=tx,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
  tmp=wav.with_suffix('.gpu.wav');m.sf.write(tmp,a.detach().float().cpu().numpy().ravel(),model.sample_rate);tmp.replace(wav)
  receipt=dict(role=role,text=t,device='cuda',seed=17,reference=ref,cache_limit=768,steps=steps,budget_reached=steps.get('used',0)>=steps.get('available',1001),sha256=hashlib.sha256(wav.read_bytes()).hexdigest());tmp=rec.with_suffix('.gpu.tmp');tmp.write_text(json.dumps(receipt,ensure_ascii=False),encoding='utf8');tmp.replace(rec);print(k,flush=True)
 impl.tqdm=orig;del model,a;gc.collect();torch.cuda.empty_cache()
