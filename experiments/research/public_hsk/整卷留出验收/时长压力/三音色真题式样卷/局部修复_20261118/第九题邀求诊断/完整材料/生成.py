from pathlib import Path
import sys,json,wave,hashlib,gc,traceback
import torch,soundfile as sf,numpy as np
root=Path.cwd();sys.path.insert(0,str(root/'app'));import ming_segment as m
p=root/'research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷/局部修复_20261118/第九题邀求诊断/完整材料';tasks=json.loads((p/'题本.json').read_text(encoding='utf8'))
torch.set_num_threads(4)
m.torchaudio.load=m.read_audio
for role in 'ABC':
 if all((p/(k+'.json')).exists() for k,r,t in tasks if r==role):continue
 model=m.MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False);m.apply_adapter(model.model,role)
 impl=sys.modules[type(model.model).__module__];ref,tx=m.REFERENCES[role];rp=str(root/'audit/experimental_adaptation_native/audio'/(ref+'.wav'))
 for k,r,text in tasks:
  if r!=role:continue
  name=k;seed=int(k.rsplit('_s',1)[1]);path=p/(name+'.wav');receipt=p/(name+'.json')
  if receipt.exists():continue
  single=k=='单次';impl.MAX_CACHE_LEN=12288 if single else 1024;limit=7800 if single else 1000
  rec=dict(name=name,text=text,role=role,seed=seed,device='cuda:0',cache=impl.MAX_CACHE_LEN,max_steps=limit)
  try:
   torch.manual_seed(17);model.prepare_prompt(rp,True);torch.manual_seed(seed)
   with torch.inference_mode():
    a=model.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=rp,prompt_text=tx,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=limit)
   x=a.detach().float().cpu().numpy().ravel();sf.write(path,x,model.sample_rate);del a
   rec.update(seconds=len(x)/model.sample_rate,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='generated')
  except Exception as e:rec.update(status='failed',reason=str(e));traceback.print_exc()
  receipt.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf8');gc.collect();torch.cuda.empty_cache()
 del model;gc.collect();torch.cuda.empty_cache()
