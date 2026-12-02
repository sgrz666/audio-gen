from pathlib import Path
import sys,json,wave,hashlib,gc,traceback
import torch,soundfile as sf,numpy as np
root=Path.cwd();sys.path.insert(0,str(root/'app'));import ming_segment as m
p=root/'research/public_hsk/整卷留出验收/时长压力';items=json.loads((p/'自编含选项压力稿.json').read_text(encoding='utf8'))
m.torchaudio.load=m.read_audio
for role in 'ABC':
 model=m.MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False);m.apply_adapter(model.model,role)
 impl=sys.modules[type(model.model).__module__];ref,tx=m.REFERENCES[role];rp=str(root/'audit/experimental_adaptation_native/audio'/(ref+'.wav'))
 for k,text in [('单次',''.join(items))]+[(f'分段{i:02}',t) for i,t in enumerate(items,1)]:
  name=role+'_'+k;path=p/(name+'.wav');receipt=p/(name+'.json')
  if receipt.exists():continue
  single=k=='单次';impl.MAX_CACHE_LEN=12288 if single else 1024;limit=7800 if single else 1000
  rec=dict(name=name,text=text,role=role,seed=17,cache=impl.MAX_CACHE_LEN,max_steps=limit)
  try:
   torch.manual_seed(17);model.prepare_prompt(rp,True);torch.manual_seed(17)
   with torch.inference_mode():
    a=model.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=rp,prompt_text=tx,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=limit)
   x=a.detach().float().cpu().numpy().ravel();sf.write(path,x,model.sample_rate);del a
   rec.update(seconds=len(x)/model.sample_rate,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='generated')
  except Exception as e:rec.update(status='failed',reason=str(e));traceback.print_exc()
  receipt.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8');gc.collect();torch.cuda.empty_cache()
 if all((p/f'{role}_分段{i:02}.wav').exists() for i in range(1,len(items)+1)):
  with wave.open(str(p/f'{role}_完整题组.wav'),'wb') as dest:
   for i in range(1,len(items)+1):
    with wave.open(str(p/f'{role}_分段{i:02}.wav')) as src:
     if i==1:dest.setparams(src.getparams())
     dest.writeframes(src.readframes(src.getnframes()))
 del model;gc.collect();torch.cuda.empty_cache()
