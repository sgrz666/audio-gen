import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import csv,json,sys,random
from pathlib import Path
import torch,torchaudio,soundfile as sf,numpy as np
root=Path.cwd()
d=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tts import MingTTS
texts=[
 ('独白','B','各位读者，图书馆下周将更换一楼的照明设备。原来安排在周三下午的读书会，改到周五上午举行，地点还是二楼的小会议室。已经报名的读者不用重新登记。如果当天不能参加，请在周四中午以前给服务台打个电话，把座位留给等候的读者。'),
 ('对话1','A','喂，我刚到车站。你上次说的那家书店，是从东门出去以后向左转吗？'),
 ('对话2','B','以前是这样走，可这几天东门正在修路。你从南门出来，过了邮局再往前走，在第二个路口右转，就能看到书店的蓝色招牌。'),
 ('对话3','A','嗯，那我先去书店取书。如果你比我先到，就在收银台旁边的长椅上等我。')]
(d/'题本.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2),encoding='utf8')
torch.set_num_threads(4)
def load(p,**kw):
 a,s=sf.read(p,dtype='float32',always_2d=True)
 return torch.from_numpy(a.T.copy()),s
torchaudio.load=load
backup=Path(r'C:/Users/dragoncat/.codex/visualizations/2026/11/11/01a1c948-0318-7181-bfff-c3b515fcd6b5/emergency_backup')
for role,k in [('B',0),('A',1)]:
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
  torch.manual_seed(17);random.seed(17);np.random.seed(17)
  with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
   m.prepare_prompt(rp,True);torch.manual_seed(17)
   a=m.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=rp,prompt_text=ref['text'].rstrip('。')+'。',use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
  sf.write(d/(label+'.wav'),a.detach().float().numpy().ravel(),m.sample_rate)
 del m,orig
