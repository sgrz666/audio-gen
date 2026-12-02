import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import csv,json,sys,random
from pathlib import Path
import torch,torchaudio,soundfile as sf,numpy as np
root=Path.cwd()
d=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tts import MingTTS
passage='嗯，我刚听完今天的天气预报。明天早晨山里可能有雾，原定七点出发的徒步活动推迟一个小时。请大家带好雨衣，在游客中心门前集合。如果到了八点雾还没有散，工作人员会带大家参观附近的自然博物馆，原来预订的午餐照常供应。'
texts=[(f'A_{seed}_{limit}','A',passage) for seed in (29,43) for limit in (512,768)]
(d/'题本.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2),encoding='utf8')
torch.set_num_threads(4)
def load(p,**kw):
 a,s=sf.read(p,dtype='float32',always_2d=True)
 return torch.from_numpy(a.T.copy()),s
torchaudio.load=load
backup=Path(r'C:/Users/dragoncat/.codex/visualizations/2026/11/11/01a1c948-0318-7181-bfff-c3b515fcd6b5/emergency_backup')
for role,k in [('A',1)]:
 m=MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cpu',text_normalization=False)
 orig=m.spkemb_extractor
 def speaker(x):
  with torch.autocast("cpu",enabled=False):return orig(x.float())
 m.spkemb_extractor=speaker
 v=torch.load(d.parent/'首尾缺字修复'/f'{role}_best.pt',map_location='cpu',weights_only=False)
 cfg=v['config']['lora']; weights=dict(m.model.named_parameters()); params=v['trainable']
 with torch.no_grad():
  for key,t in params.items():
   if '.lora_B.' in key:continue
   if '.lora_A.' in key:
    w=weights[key.split('.lora_A.')[0].replace('model.base_model.model.','model.',1)+'.weight']
    w.copy_(w.float()+(params[key.replace('.lora_A.','.lora_B.')].float()@t.float())*(cfg['lora_alpha']/cfg['r']))
   else:weights[key].copy_(t)
 del weights,params,v
 ref=json.loads((backup/f'adaptation_evaluation/ming05/cluster_{k}/adapted/config.json').read_text(encoding='utf8'))['reference']
 rp=str(root/'audit/experimental_adaptation_native/audio'/(ref['sample_id']+'.wav'))
 for label,r,text in texts:
  if r!=role:continue
  _,seed,limit=label.split('_')
  mod=sys.modules[type(m.model).__module__]
  mod.MAX_CACHE_LEN=int(limit)
  print(label,flush=True)
  torch.manual_seed(17);random.seed(17);np.random.seed(17)
  with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
   m.prepare_prompt(rp,True);torch.manual_seed(int(seed))
   a=m.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=rp,prompt_text=ref['text'].rstrip('。')+'。',use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
  sf.write(d/(label+'.wav'),a.detach().float().numpy().ravel(),m.sample_rate)
 del m,orig
