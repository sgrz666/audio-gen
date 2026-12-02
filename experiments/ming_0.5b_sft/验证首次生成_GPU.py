"""Paired first-take stability experiment using the project B checkpoint (Linux CUDA)."""
import argparse,hashlib,json,random,sys
from pathlib import Path
import numpy as np
import torch,soundfile as sf
pa=argparse.ArgumentParser()
for name in ('repo','model','checkpoint','reference','output'):pa.add_argument('--'+name,type=Path,required=True)
a=pa.parse_args();sys.path.insert(0,str(a.repo))
from ming_tts import MingTTS
from sft.model import configure_training
from sft.checkpoint import restore_parameters
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert digest(a.checkpoint)=='d8ae04dc2df63ce889d0a1eac0c4eb30c4802314f1a07ffb006079b868470a96'
assert digest(a.reference)=='b3897638c2174e333a7a9cac7ee0aebb61ed1e331c7915bb4dd874548b02e8b0'
a.output.mkdir(exist_ok=False,parents=True)
m=MingTTS(str(a.model),device='cuda:0',text_normalization=False)
v=torch.load(a.checkpoint,map_location='cpu',weights_only=False);m.model.float();m.model.audio.requires_grad_(False);configure_training(m.model,v['config']);restore_parameters(m.model,v['trainable']);params=dict(m.model.named_parameters())
assert all(torch.equal(params[k].detach().cpu(),t) for k,t in v['trainable'].items())
m.model.model=m.model.model.merge_and_unload();m.model.eval().to(torch.bfloat16);m.model.model.config.use_cache=True;del params,v
ref='这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样'
cases=['啊,忘在抽屉里了多亏你提醒我,不然就糟了','啊，车到了。','嗯，我知道了。','喂，你听得清吗？','小李今天值班。','明天九点集合。','请把报名表交到服务台，工作人员核对姓名以后会发给你一张号码牌，请收好号码牌再到等候区休息。']
def seed(n):
 random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
seed(17);m.prepare_prompt(str(a.reference),True)
for i,t in enumerate(cases):
 for boundary in (False,True):
  for n in (17,29,43):
   seed(n);w=m.synthesize(task='TTS',text=t,language_id='Chinese',prompt_wav_path=str(a.reference),prompt_text=ref+('。' if boundary else ''),use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
   p=a.output/f'{i}_{int(boundary)}_{n}.wav';sf.write(p,w.detach().float().cpu().numpy().ravel(),m.sample_rate)
   with (a.output/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(case_id=str(i),seed=n,text=t,boundary=boundary,audio=p.name,audio_sha256=digest(p),runtime_status='generated'),ensure_ascii=False)+'\n')
