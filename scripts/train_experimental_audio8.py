import sys,os,json,time,traceback,random,math
from pathlib import Path
import numpy as np,torch
R=Path('/root/autodl-tmp/hh2');repo=R/'external/Audio8_TTS';sys.path.insert(0,str(repo));os.chdir(repo);import audio8_tts_sft as module
c=sys.argv[1];D=Path('/root/autodl-fs/hh2/data/audio8_adaptation');O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/audio8')/f'cluster_{c}';O.mkdir(parents=True,exist_ok=True);start=time.monotonic();original_eval=module.Audio8TTSTrainer.evaluate;original_train=module.Audio8TTSTrainer.train

def evaluate(self,*args,**kwargs):
 states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());random.seed(20261114);np.random.seed(20261114);torch.manual_seed(20261114);torch.cuda.manual_seed_all(20261114)
 try:
  result=original_eval(self,*args,**kwargs)
  with (O/'validation.jsonl').open('a') as f:f.write(json.dumps({'step':self.state.global_step,'metrics':result})+'\n')
  return result
 finally:random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])
def train(self,*args,**kwargs):
 protocol=json.loads(Path('/root/autodl-fs/hh2/data/experimental_adaptation/protocol.json').read_text());assert len(self.train_dataset)==protocol['clusters'][c]['train']['records'];assert len(self.eval_dataset)==20
 # Fail before training if any official encoder sequence exceeds the model context.
 lengths=[self.train_dataset[i]['input_ids'].shape[-1] for i in range(len(self.train_dataset))];(O/'data_validation.json').write_text(json.dumps({'records':len(lengths),'max_tokens':max(lengths),'truncation':False}))
 self.evaluate(metric_key_prefix='baseline');result=original_train(self,*args,**kwargs);(O/'selected.json').write_text(json.dumps({'checkpoint':self.state.best_model_checkpoint,'metric':self.state.best_metric,'global_step':self.state.global_step},indent=2));return result
module.Audio8TTSTrainer.evaluate=evaluate;module.Audio8TTSTrainer.train=train
args={'model_name_or_path':'/root/autodl-fs/hh2/models/Edge0__Audio8-TTS-Realistic-Air','train_jsonl':str(D/f'cluster_{c}_train.jsonl'),'eval_jsonl':str(D/f'cluster_{c}_validation.jsonl'),'output_dir':str(O/'model'),'max_length':'2048','per_device_train_batch_size':'2','per_device_eval_batch_size':'1','gradient_accumulation_steps':'8','learning_rate':'1e-5','num_train_epochs':'10','warmup_ratio':'.01','lr_scheduler_type':'cosine','weight_decay':'0','max_grad_norm':'1','logging_steps':'5','save_strategy':'epoch','eval_strategy':'epoch','save_total_limit':'1','save_only_model':'true','load_best_model_at_end':'true','metric_for_best_model':'loss','greater_is_better':'false','dataloader_num_workers':'0','bf16':'true','gradient_checkpointing':'false','report_to':'none','remove_unused_columns':'false','do_train':'true','do_eval':'true','seed':'20261113','data_seed':'20261113','disable_tqdm':'true'}
(O/'config.json').write_text(json.dumps({'arguments':args,'scope':'experimental provisional speakers; no exact optimizer resume; selected model export only','validation_seed':20261114},indent=2));sys.argv=['audio8_tts_sft']+[item for k,v in args.items() for item in ['--'+k,v]];torch.cuda.reset_peak_memory_stats()
try:
 module.main();report={'status':'completed','cluster':c,'elapsed_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'selected':json.loads((O/'selected.json').read_text()),'quality_approved':False}
except Exception:
 report={'status':'failed','cluster':c,'error':traceback.format_exc(),'elapsed_seconds':time.monotonic()-start};(O/'report.json').write_text(json.dumps(report,indent=2));raise
(O/'report.json').write_text(json.dumps(report,indent=2));print('TRAINING_REPORT',json.dumps(report),flush=True)
