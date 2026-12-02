from pathlib import Path
import sys,json,time,gc,hashlib,traceback,random
import torch,numpy as np,soundfile as sf
root=Path.cwd();sys.path.insert(0,str(root/'app'));import ming_segment as m
p=root/'research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷/局部修复_20261118';d=p/'共因诊断'
prior=json.loads((p/'题本.json').read_text(encoding='utf8'))
while not all((p/(x[0]+'.json')).exists() for x in prior):time.sleep(5)
time.sleep(10)
tasks=json.loads((d/'实验清单.json').read_text(encoding='utf8'));torch.set_num_threads(4);m.torchaudio.load=m.read_audio
for adapter in [False,True]:
 for role in 'ABC':
  batch=[x for x in tasks if x['adapter']==adapter and x['role']==role and not (d/(x['id']+'.json')).exists()]
  if not batch:continue
  model=m.MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False)
  if adapter:m.apply_adapter(model.model,role)
  impl=sys.modules[type(model.model).__module__];impl.MAX_CACHE_LEN=1024
  ref,tx=m.REFERENCES[role];rp=str(root/'audit/experimental_adaptation_native/audio'/(ref+'.wav'))
  for task in batch:
   rec=dict(task,device='cuda:0',reference=ref,prompt_text=tx,cache=1024,sigma=.25,temperature=0.,raw_text=True,trim_silence=False,max_decode_steps=1000)
   start=time.monotonic();steps={};original=impl.tqdm
   def tracked(it,*args,**kw):
    steps['available']=len(it)
    for n,v in enumerate(original(it,*args,**kw)):
     steps['used']=n+1;yield v
   impl.tqdm=tracked
   try:
    torch.manual_seed(17);model.prepare_prompt(rp,True);torch.manual_seed(task['seed'])
    with torch.inference_mode():a=model.synthesize(task='TTS',text=task['text'],language_id='Chinese',prompt_wav_path=rp,prompt_text=tx,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=task['cfg'],sigma=.25,temperature=0.,max_decode_steps=1000)
    x=a.detach().float().cpu().numpy().ravel();f=d/(task['id']+'.wav');sf.write(f,x,model.sample_rate);del a
    rec.update(status='generated',seconds=len(x)/model.sample_rate,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
   except Exception as e:rec.update(status='failed',reason=str(e));traceback.print_exc()
   finally:impl.tqdm=original
   rec.update(elapsed_seconds=time.monotonic()-start,steps=steps)
   (d/(task['id']+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8');print(task['id'],rec['status'],flush=True)
   gc.collect();torch.cuda.empty_cache()
  del model;gc.collect();torch.cuda.empty_cache()
(d/'GPU完成.json').write_text(json.dumps({'completed':True,'tasks':len(tasks)}),encoding='utf8')
