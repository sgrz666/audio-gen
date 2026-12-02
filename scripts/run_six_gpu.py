import sys,json,torch,hashlib,os
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root/'app'));import ming_segment as m
p=root/'research/public_hsk/整卷留出验收';out=p/'GPU首次验证';out.mkdir(exist_ok=True)
cases=json.loads((p/'首轮36条/题本.json').read_text(encoding='utf8'))
m.torchaudio.load=m.read_audio
for role in 'ABC':
 model=m.MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False)
 m.apply_adapter(model.model,role);impl=sys.modules[type(model.model).__module__];impl.MAX_CACHE_LEN=768
 ref,tx=m.REFERENCES[role];rp=str(root/'audit/experimental_adaptation_native/audio'/(ref+'.wav'))
 for label,r,text in cases:
  if role!=r:continue
  torch.manual_seed(17);model.prepare_prompt(rp,True);torch.manual_seed(17)
  with torch.inference_mode():
   a=model.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=rp,prompt_text=tx,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
  wav=out/(label+'.wav');m.sf.write(wav,a.detach().float().cpu().numpy().ravel(),model.sample_rate)
  with (out/'记录.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(label=label,text=text,role=r,seed=17,seconds=a.numel()/model.sample_rate,sha256=hashlib.sha256(wav.read_bytes()).hexdigest()),ensure_ascii=False)+'\n')
 del model;torch.cuda.empty_cache()
(out/'题本.json').write_text(json.dumps(cases,ensure_ascii=False),encoding='utf8')
