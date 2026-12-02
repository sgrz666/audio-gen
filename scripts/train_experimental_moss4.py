import importlib.util,sys,os,json,time,random,math,traceback
from pathlib import Path
import numpy as np,torch
from safetensors.torch import save_file
from peft import LoraConfig,inject_adapter_in_model
R=Path('/root/autodl-tmp/hh2');repo=R/'external/MOSS-TTS';folder=repo/'moss_tts_local_v1.5/finetuning';sys.path[:0]=[str(folder),str(repo)];spec=importlib.util.spec_from_file_location('moss_native_sft',folder/'sft.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
c=sys.argv[1];D=Path('/root/autodl-fs/hh2/data/moss4_adaptation');O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/moss4')/f'cluster_{c}';O.mkdir(parents=True,exist_ok=True);base='/root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-TTS-Local-Transformer-v1.5';codec='/root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-Audio-Tokenizer-v2';lora={'r':16,'lora_alpha':32,'lora_dropout':.05,'target_modules':['q_proj','k_proj','v_proj','o_proj'],'bias':'none'};start=time.monotonic();best=float('inf');context={}
oldprocessor=mod.build_processor;oldload=mod.load_training_model

def build_processor(*args,**kwargs):
 proc=oldprocessor(*args,**kwargs);rows=list(map(json.loads,(D/f'cluster_{c}_validation.jsonl').read_text().splitlines()));context['validation']=mod.MossTTSLocalV15SFTDataset(records=rows,processor=proc,n_vq=None);assert len(context['validation'])==20;return proc

def evaluate(model,step,epoch):
 states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());torch.manual_seed(20261114);torch.cuda.manual_seed_all(20261114);modes=[(m,m.training) for m in model.modules()];model.eval();val=context['validation'];values=[];weights=mod.parse_channelwise_loss_weight('1,32',int(model.config.n_vq)+1)
 try:
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   for i in range(len(val)):
    b=mod.move_batch_to_device(val.collate_fn([val[i]]),torch.device('cuda'));loss=mod.compute_supervised_loss(model,input_ids=b['input_ids'],attention_mask=b['attention_mask'],labels=b['labels'],channelwise_loss_weight=weights);values.append(float(loss))
  value=sum(values)/len(values);assert math.isfinite(value);rec={'step':step,'epoch':epoch,'mean_loss':value,'count':len(values)}
  with (O/'validation.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  print('VALIDATION',json.dumps(rec),flush=True);return rec
 finally:
  for m,mode in modes:m.training=mode
  random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])
def load(*args,**kwargs):
 model=oldload(*args,**kwargs);model.requires_grad_(False);model.transformer=inject_adapter_in_model(LoraConfig(**lora),model.transformer);count=sum(p.numel() for p in model.parameters() if p.requires_grad);assert count>0;(O/'scope.json').write_text(json.dumps({'method':'experimental LoRA injection into global Qwen3 attention; native official MOSS loss and batching','not_official_recipe':True,'lora':lora,'trainable_parameters':count,'human_approved':False},indent=2));evaluate(model,0,0);return model

def save_checkpoint(*,accelerator,model,model_path,codec_path,output_dir,train_args,global_step,epoch):
 global best
 net=accelerator.unwrap_model(model);rec=evaluate(net,global_step,epoch);state={k:v.detach().cpu().contiguous() for k,v in net.named_parameters() if v.requires_grad};temp=O/'latest.safetensors.tmp';save_file(state,str(temp));temp.replace(O/'latest.safetensors')
 if rec['mean_loss']<best:
  best=rec['mean_loss'];temp=O/'best.safetensors.tmp';save_file(state,str(temp));temp.replace(O/'best.safetensors');(O/'selected.json').write_text(json.dumps(rec,indent=2))
 (O/'resolved_config.json').write_text(json.dumps(train_args,indent=2));(O/'progress.json').write_text(json.dumps({'step':global_step,'epoch':epoch}));print('ADAPTER_SAVED',global_step,flush=True)
mod.build_processor=build_processor;mod.load_training_model=load;mod.save_checkpoint=save_checkpoint
args={'model-path':base,'codec-path':codec,'train-jsonl':str(D/f'cluster_{c}_train.jsonl'),'output-dir':str(O),'per-device-batch-size':'1','gradient-accumulation-steps':'8','learning-rate':'2e-5','num-epochs':'10','mixed-precision':'bf16','attn-implementation':'sdpa','channelwise-loss-weight':'1,32','save-every-epochs':'2','logging-steps':'10','seed':'20261113'};sys.argv=['sft']+[item for k,v in args.items() for item in ['--'+k,v]]+['--gradient-checkpointing'];(O/'config.json').write_text(json.dumps({'args':args,'lora':lora,'checkpoint_scope':'adapter weights, no exact optimizer resume'},indent=2));torch.cuda.reset_peak_memory_stats()
try:
 mod.main();report={'status':'completed','cluster':c,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'selected':json.loads((O/'selected.json').read_text()),'quality_approved':False}
except Exception:
 report={'status':'failed','cluster':c,'error':traceback.format_exc(),'elapsed_seconds':time.monotonic()-start};(O/'report.json').write_text(json.dumps(report,indent=2));raise
(O/'report.json').write_text(json.dumps(report,indent=2));print('TRAINING_REPORT',json.dumps(report),flush=True)
