"""Experimental Tiny supervised acoustic-head tuning; no changes to the base checkpoint."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import torch
import soundfile as sf
root=Path('/root/autodl-tmp/hh2')
base=root/'cloud1129'
out=root/'tiny_lora_1129'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tiny.api import MingTinyTTS
weights=Path('/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny')
api=MingTinyTTS.from_pretrained(str(weights),device='cuda:0',dtype='bf16',moe_backend='auto',runtime_state_dtype='auto',text_normalization=False)
net=api.engine.model.eval()
net.requires_grad_(False)
head=net.flowloss.cfm.model.final_layer.linear
head.float().requires_grad_(True)
torch.manual_seed(1129)
cond_proj=net.flowloss.cfm.model.c_embedder.cond_embedder
down=torch.nn.Linear(cond_proj.in_features,8,bias=False,device='cuda',dtype=torch.float32)
up=torch.nn.Linear(8,cond_proj.out_features,bias=False,device='cuda',dtype=torch.float32)
torch.nn.init.zeros_(up.weight)
def low_rank_condition(module,args,result):
    return result+up(down(args[0].float())).to(result.dtype)
cond_proj.register_forward_hook(low_rank_condition)
head=torch.nn.ModuleDict({'output':head,'down':down,'up':up})
import numpy as np
refs={r['role']:r for r in json.loads((base/'cloud_reference_manifest.json').read_text())}
rows=list(map(json.loads,(root/'tiny_holdout.jsonl').read_text().splitlines()))
for condition in ['sft']:
 folder=out/('holdout_'+condition);folder.mkdir(exist_ok=True)
 for role in 'BCA':
  if condition=='base':head.load_state_dict(initial)
  else:
   state=out/role/'resume.pt'
   required={'A':668,'B':114,'C':274}[role]
   deadline=time.monotonic()+1800
   while not state.exists() or torch.load(state,weights_only=True)['step']<required:
    if time.monotonic()>deadline:raise TimeoutError(role)
    time.sleep(5)
   saved=torch.load(out/role/'candidate.pt',weights_only=True);head.load_state_dict(saved['head'])
  ref=refs[role]
  for row in rows:
   if row['category']!=role or (condition=='base' and row['group']=='historical_paper'):continue
   wav=folder/(row['case_id']+'.wav')
   if wav.exists():continue
   t=time.monotonic()
   result=api.generate(task='seed',text=row['text'],prompt_wav=str(base/ref['audio']),prompt_text=ref['text'],target_language='Chinese',seed=row['seed'],raw_text=True,trim_silence=False,cfg_scale=2.,sigma=.25,temperature=0.,flow_steps=10,max_decode_steps=1000)
   y=result.waveform.detach().float().cpu().reshape(-1).numpy();assert np.isfinite(y).all() and y.size
   sf.write(str(wav)+'.tmp',y,api.sample_rate,format='WAV',subtype='PCM_16');Path(str(wav)+'.tmp').replace(wav)
   with (folder/'run.jsonl').open('a') as f:f.write(json.dumps(dict(**row,seconds=len(y)/api.sample_rate,elapsed=time.monotonic()-t,sha256=hashlib.sha256(wav.read_bytes()).hexdigest()))+'\n')

