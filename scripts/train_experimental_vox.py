"""Experimental speaker LoRA, official trainer; auto-filtered labels are not human-approved."""
import hashlib,importlib.util,json,math,os,random,shutil,sys,time,traceback
from pathlib import Path
import numpy as np,torch
R=Path('/root/autodl-tmp/hh2');D=Path('/root/autodl-fs/hh2/data/experimental_adaptation');c=sys.argv[1];protocol=json.loads((D/'protocol.json').read_text());assert hashlib.sha256((D/'protocol.json').read_bytes()).hexdigest()==(D/'protocol.sha256').read_text().strip();info=protocol['clusters'][c]
O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/voxcpm2')/('cluster_'+c);O.mkdir(parents=True,exist_ok=True);stage=R/'data/experimental_adaptation/audio';stage.mkdir(parents=True,exist_ok=True)
for split in ['train','validation','test']:
 p=D/f'cluster_{c}_{split}.jsonl';assert hashlib.sha256(p.read_bytes()).hexdigest()==info[split]['manifest_sha256']
 for row in map(json.loads,p.read_text().splitlines()):
  src=Path('/root/autodl-fs/hh2/data/emotion_inputs/audio')/(row['sample_id']+'.wav');dst=Path(row['audio'])
  if not dst.exists():shutil.copy2(src,dst)
  assert hashlib.sha256(dst.read_bytes()).hexdigest()==row['input_sha256']
steps=info['voxcpm_steps'];interval=max(1,steps//4)
config={'pretrained_path':'/root/autodl-tmp/hh2/models/VoxCPM2-training-cache','train_manifest':str(D/f'cluster_{c}_train.jsonl'),'val_manifest':str(D/f'cluster_{c}_validation.jsonl'),'sample_rate':16000,'out_sample_rate':48000,'batch_size':2,'grad_accum_steps':8,'num_workers':2,'num_iters':steps,'max_steps':steps,'log_interval':5,'valid_interval':interval,'save_interval':interval,'learning_rate':1e-4,'weight_decay':0.01,'warmup_steps':max(2,math.ceil(steps*.1)),'max_grad_norm':1.,'save_path':str(O/'checkpoints'),'tensorboard':str(O/'tensorboard'),'lora':{'enable_lm':True,'enable_dit':True,'enable_proj':False,'r':32,'alpha':32,'dropout':0.0}}
(O/'config.json').write_text(json.dumps(config,indent=2));(O/'scope.json').write_text(json.dumps({'experimental_only':True,'human_identity_confirmed':False,'human_transcript_approved':False,'protocol_sha256':hashlib.sha256((D/'protocol.json').read_bytes()).hexdigest(),'cluster':c,'dataset':info,'validation_rng_seed':20261114,'base_train_commit':'19b6bf7590025418821a86dcb817504e0ad7e5df'},ensure_ascii=False,indent=2))
spec=importlib.util.spec_from_file_location('official_train',R/'scripts/train_voxcpm_finetune_v203.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
original_validate=mod.validate

def validate(*args,**kwargs):
 tracker=args[4];old=tracker.log_metrics;step=kwargs.get('step',0);states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
 random.seed(20261114);np.random.seed(20261114);torch.manual_seed(20261114);torch.cuda.manual_seed_all(20261114)
 def capture(metrics,*a,**kw):
  if kw.get('split')=='val':
   rec={'step':step,'metrics':metrics,'time_unix':time.time()};assert all(math.isfinite(float(v)) for v in metrics.values())
   with (O/'validation.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  return old(metrics,*a,**kw)
 tracker.log_metrics=capture
 try:return original_validate(*args,**kwargs)
 finally:
  tracker.log_metrics=old;random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])
mod.validate=validate
random.seed(protocol['training_seed']);np.random.seed(protocol['training_seed']);torch.manual_seed(protocol['training_seed']);torch.cuda.manual_seed_all(protocol['training_seed'])
original_step=torch.optim.AdamW.step;times=[]
def measured_step(self,*args,**kwargs):
 torch.cuda.synchronize();times.append(time.perf_counter());return original_step(self,*args,**kwargs)
torch.optim.AdamW.step=measured_step
start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
try:
 mod.train(**config);torch.cuda.synchronize();vals=[json.loads(x) for x in (O/'validation.jsonl').read_text().splitlines()];best=min(vals,key=lambda x:x['metrics']['loss/total']);checkpoint=O/'checkpoints'/f"step_{best['step']:07d}";assert (checkpoint/'lora_weights.safetensors').is_file()
 report={'status':'completed','cluster':c,'optimizer_steps_observed_this_process':len(times),'planned_optimizer_steps':steps,'elapsed_seconds':time.perf_counter()-start,'intervals_s':[b-a for a,b in zip(times,times[1:])],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'selected_checkpoint':str(checkpoint),'selected_validation':best,'quality_approved':False}
except Exception:
 report={'status':'failed','cluster':c,'elapsed_seconds':time.perf_counter()-start,'error':traceback.format_exc()};(O/'report.json').write_text(json.dumps(report,indent=2));raise
(O/'report.json').write_text(json.dumps(report,indent=2));print('TRAINING_REPORT',json.dumps(report),flush=True)
