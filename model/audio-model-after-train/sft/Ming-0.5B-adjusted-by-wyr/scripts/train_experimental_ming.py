"""Ming official SFT with fixed held-out validation and retained best checkpoint."""
import sys,os,json,math,time,shutil,hashlib,traceback
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');repo=R/'external/Ming-3.0-tts';sys.path.insert(0,str(repo));os.chdir(repo)
import torch,yaml
from transformers import AutoTokenizer
from configuration_bailingmm import BailingMMConfig
from sft.data import TTSDataset
from sft.model import DenseSFT
from sft.checkpoint import rng_state,restore_rng,trainable_state,FORMAT_VERSION
import sft.train as trainer
c=sys.argv[1];D=Path('/root/autodl-fs/hh2/data/ming_adaptation');P=Path('/root/autodl-fs/hh2/data/experimental_adaptation');protocol=json.loads((P/'protocol.json').read_text());assert hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest()==(P/'protocol.sha256').read_text().strip()
O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/ming05')/('cluster_'+c);O.mkdir(parents=True,exist_ok=True)
config=yaml.safe_load((repo/'sft/configs/dense_lora.yaml').read_text());config.update(model_path=str(R/'models/Ming-3.0-tts-0.5b'),train_data=str(D/f'cluster_{c}_train.jsonl'),output_dir=str(O),epochs=10,seed=20261113,keep_last_checkpoints=1)
tokenizer=AutoTokenizer.from_pretrained(config['model_path'],trust_remote_code=True);model_config=BailingMMConfig.from_pretrained(config['model_path'])
dataset=TTSDataset([config['train_data']],tokenizer,model_config);val=TTSDataset([str(D/f'cluster_{c}_validation.jsonl')],tokenizer,model_config)
assert len(dataset)==protocol['clusters'][c]['train']['records'];assert len(val)==20 and not val.filtered
steps=sum(len(dataset.batch_plan(epoch=e,seed=20261113,token_budget=2048,rank=0,world_size=1,sort_buffer=256)) for e in range(10))
config.update(warmup_steps=max(2,math.ceil(.1*steps)),save_every_steps=max(1,steps//4));cp=O/'config.yaml';cp.write_text(yaml.safe_dump(config));(O/'scope.json').write_text(json.dumps({'experimental_only':True,'human_approved':False,'same_sample_ids':True,'epochs':10,'planned_steps':steps,'validation_seed':20261114,'selection':'minimum mean per-utterance held-out total loss','checkpoint_policy':'best trainable parameters plus latest resumable checkpoint; no test selection'},indent=2))
original_save=trainer.save_checkpoint;best=float('inf');start=time.monotonic();evaluations=[]
def evaluate(network,step):
 state=rng_state();modes=[(m,m.training) for m in network.modules()];torch.manual_seed(20261114);torch.cuda.manual_seed_all(20261114)
 evaluator=DenseSFT(network,config['model_path'],speaker_dropout=0).eval();values=[]
 try:
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   for i in range(len(val)):
    losses=evaluator([val[i]]);values.append({k:float(losses[k]) for k in ('loss','flow_loss','stop_loss')})
  result={'step':step,'count':len(values),'metrics':{k:sum(r[k] for r in values)/len(values) for k in values[0]}}
  assert all(math.isfinite(v) for v in result['metrics'].values());evaluations.append(result)
  with (O/'validation.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
  print('VALIDATION',json.dumps(result),flush=True);return result
 finally:
  for m,mode in modes:m.training=mode
  restore_rng(state)
def save(directory,network,optimizer,scheduler,cfg,progress,states,fingerprint):
 global best
 path=original_save(directory,network,optimizer,scheduler,cfg,progress,states,fingerprint)
 result=evaluate(network,progress['step'])
 if result['metrics']['loss']<best:
  best=result['metrics']['loss'];tmp=O/'best.pt.tmp';torch.save({'format_version':FORMAT_VERSION,'trainable':trainable_state(network),'config':cfg,'progress':progress,'scope':'selected inference parameters; latest checkpoint separately retains optimizer'},tmp);tmp.replace(O/'best.pt');(O/'selected.json').write_text(json.dumps({'source_checkpoint':str(path),'validation':result},indent=2))
 return path
trainer.save_checkpoint=save
original_configure=trainer.configure_training
def configure(network,cfg):
 result=original_configure(network,cfg);evaluate(network,0);return result
trainer.configure_training=configure
sys.argv=['sft.train','--config',str(cp)];torch.cuda.reset_peak_memory_stats()
try:
 trainer.main();report={'status':'completed','cluster':c,'steps':steps,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'selected':json.loads((O/'selected.json').read_text()),'quality_approved':False}
except Exception:
 report={'status':'failed','cluster':c,'error':traceback.format_exc(),'elapsed_seconds':time.monotonic()-start};(O/'report.json').write_text(json.dumps(report,indent=2));raise
(O/'report.json').write_text(json.dumps(report,indent=2));print('TRAINING_REPORT',json.dumps(report),flush=True)

