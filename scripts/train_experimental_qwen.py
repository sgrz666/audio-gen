"""Official Qwen single-speaker full SFT objective, SDPA, held-out selection and bounded exports."""
import sys,os,json,time,random,math,shutil,traceback,gc
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file
R=Path('/root/autodl-tmp/hh2');repo=R/'external/Qwen3-TTS';sys.path[:0]=[str(repo),str(repo/'finetuning')]
from dataset import TTSDataset
from qwen_tts import Qwen3TTSModel
c=sys.argv[1];P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');D=Path('/root/autodl-fs/hh2/data/qwen_adaptation');O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/qwen17')/f'cluster_{c}';O.mkdir(parents=True,exist_ok=True);base=Path('/root/autodl-fs/hh2/models/Qwen__Qwen3-TTS-12Hz-1.7B-Base');seed=20261113
random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);start=time.monotonic()
engine=Qwen3TTSModel.from_pretrained(str(base),dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda:0',local_files_only=True);model=engine.model;model.speaker_encoder.requires_grad_(False)
trainrows=list(map(json.loads,(D/f'cluster_{c}_train.jsonl').read_text().splitlines()));valrows=list(map(json.loads,(D/f'cluster_{c}_validation.jsonl').read_text().splitlines()));protocol=json.loads((P/'protocol.json').read_text());assert len(trainrows)==protocol['clusters'][c]['train']['records'];assert len(valrows)==20
trainset=TTSDataset(trainrows,engine.processor,model.config);valset=TTSDataset(valrows,engine.processor,model.config)
# Cache official dataset products on CPU; all rows share one fixed training reference.
trainitems=[trainset[i] for i in range(len(trainset))];valitems=[valset[i] for i in range(len(valset))]
loader=DataLoader(trainitems,batch_size=2,shuffle=True,collate_fn=trainset.collate_fn,generator=torch.Generator().manual_seed(seed));vloader=DataLoader(valitems,batch_size=1,shuffle=False,collate_fn=valset.collate_fn)
optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-6,weight_decay=.01)
config={'model':'Qwen3-TTS-12Hz-1.7B-Base','mode':'official full SFT objective; frozen detached speaker encoder','epochs':10,'batch_size':2,'gradient_accumulation':4,'lr':2e-6,'seed':seed,'attention':'sdpa','checkpoint_policy':'best held-out validation model export; no optimizer resume; interrupted run must restart reproducibly','speaker_name':f'candidate_cluster_{c}','human_approved':False};(O/'config.json').write_text(json.dumps(config,indent=2));step=0;best=float('inf');target_embedding=None

def loss_for(batch):
 global target_embedding
 b={k:v.to('cuda') for k,v in batch.items()};ids=b['input_ids'];codes=b['codec_ids'];mask=b['codec_mask']
 with torch.no_grad():speaker=model.speaker_encoder(b['ref_mels'].to(model.dtype)).detach()
 if target_embedding is None:target_embedding=speaker[0].detach().cpu()
 text=model.talker.model.text_embedding(ids[:,:,0])*b['text_embedding_mask'];codec=model.talker.model.codec_embedding(ids[:,:,1])*b['codec_embedding_mask'];codec[:,6,:]=speaker;emb=text+codec
 for i in range(1,16):emb=emb+model.talker.code_predictor.get_input_embeddings()[i-1](codes[:,:,i])*mask.unsqueeze(-1)
 output=model.talker(inputs_embeds=emb[:,:-1,:],attention_mask=b['attention_mask'][:,:-1],labels=b['codec_0_labels'][:,1:],output_hidden_states=True)
 hidden=output.hidden_states[0][-1];_,sub=model.talker.forward_sub_talker_finetune(codes[mask],hidden[mask[:,:-1]])
 return output.loss+.3*sub

def evaluate(epoch):
 states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());torch.manual_seed(20261114);torch.cuda.manual_seed_all(20261114);model.eval();values=[]
 with torch.no_grad():
  for b in vloader:values.append(float(loss_for(b)))
 model.train();random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3]);value=sum(values)/len(values);assert math.isfinite(value)
 rec={'epoch':epoch,'step':step,'count':20,'mean_loss':value}
 with (O/'validation.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 print('VALIDATION',json.dumps(rec),flush=True);return rec

def export(rec):
 out=O/'best';out.mkdir(exist_ok=True)
 for p in base.iterdir():
  if p.is_file() and p.suffix not in ['.safetensors','.bin'] and not p.name.startswith('hh2'):shutil.copy2(p,out/p.name)
 codec=out/'speech_tokenizer'
 if not codec.exists():codec.symlink_to(base/'speech_tokenizer',target_is_directory=True)
 cfg=json.loads((base/'config.json').read_text());cfg['tts_model_type']='custom_voice';cfg['talker_config']['spk_id']={config['speaker_name']:3000};cfg['talker_config']['spk_is_dialect']={config['speaker_name']:False};(out/'config.json').write_text(json.dumps(cfg,indent=2))
 state={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items() if not k.startswith('speaker_encoder')};state['talker.model.codec_embedding.weight'][3000]=target_embedding.to(state['talker.model.codec_embedding.weight'].dtype);temp=out/'model.safetensors.tmp';save_file(state,str(temp));temp.replace(out/'model.safetensors');del state;gc.collect();(O/'selected.json').write_text(json.dumps(rec,indent=2));print('SELECTED',rec,flush=True)
try:
 torch.cuda.reset_peak_memory_stats();evaluate(0);model.train()
 for epoch in range(10):
  optimizer.zero_grad(set_to_none=True)
  for i,b in enumerate(loader):
   loss=loss_for(b);assert torch.isfinite(loss);group_start=(i//4)*4;divisor=min(4,len(loader)-group_start);(loss/divisor).backward()
   if (i+1)%4==0 or i+1==len(loader):
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1
    rec={'epoch':epoch,'step':step,'loss':float(loss.detach()),'gradient_norm':float(norm)}
    with (O/'train.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    if step%10==0:print(json.dumps(rec),flush=True)
  if (epoch+1)%2==0:
   rec=evaluate(epoch+1)
   if rec['mean_loss']<best:best=rec['mean_loss'];export(rec)
 report={'status':'completed','cluster':c,'optimizer_steps':step,'epochs':10,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'selected':json.loads((O/'selected.json').read_text()),'quality_approved':False,'resume':'No optimizer checkpoint; completed selected model is fully exported'}
except Exception:
 report={'status':'failed','cluster':c,'step':step,'error':traceback.format_exc()};(O/'report.json').write_text(json.dumps(report,indent=2));raise
(O/'report.json').write_text(json.dumps(report,indent=2));print('TRAINING_REPORT',json.dumps(report),flush=True)
