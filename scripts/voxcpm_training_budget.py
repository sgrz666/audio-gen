"""Engineering-only official LoRA train/resume check; no speaker adaptation claim."""
import importlib.util,json,time,sys,hashlib,os,random
from pathlib import Path
import torch,numpy as np
R=Path('/root/autodl-tmp/hh2');P=Path('/root/autodl-tmp/hh2/evaluation/voxcpm_training_budget');P.mkdir(parents=True,exist_ok=True)
phase=sys.argv[1];assert phase in ['initial','resume']
refs=json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text())
rows=[]
for ref in refs:
    path=Path('/root/autodl-fs/hh2/references')/ref['audio'];assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256']
    rows.append({'audio':str(path),'text':ref['text'],'dataset_id':0})
(P/'engineering_only_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
config={'pretrained_path':'/root/autodl-fs/hh2/models/openbmb__VoxCPM2','train_manifest':str(P/'engineering_only_manifest.jsonl'),'val_manifest':'','sample_rate':16000,'out_sample_rate':48000,'batch_size':2,'grad_accum_steps':8,'num_workers':0,'num_iters':50 if phase=='initial' else 55,'max_steps':55,'log_interval':1,'valid_interval':1000,'save_interval':1000,'learning_rate':1e-4,'warmup_steps':2,'max_grad_norm':1.,'save_path':str(P/'checkpoints'),'tensorboard':str(P/'logs'),'lora':{'enable_lm':True,'enable_dit':True,'enable_proj':False,'r':32,'alpha':32,'dropout':0.0}}
(P/(phase+'_config.json')).write_text(json.dumps(config,indent=2))
(P/'NOT_A_TRAINED_SPEAKER.json').write_text(json.dumps({'purpose':'Forward/backward, checkpoint, optimizer/scheduler resume and inference-load engineering test only','data':'Three unverified development references from different candidate speakers, not an identity-labeled corpus','quality_claim':False,'deliverable_adapter':False,'training_ready_corpus':False},indent=2))
spec=importlib.util.spec_from_file_location('official_train',R/'scripts/train_voxcpm_finetune_v203.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
torch.manual_seed(20261113);np.random.seed(20261113);random.seed(20261113)
times=[];original_step=torch.optim.AdamW.step
def measured_step(self,*args,**kwargs):
    torch.cuda.synchronize();times.append(time.perf_counter());return original_step(self,*args,**kwargs)
torch.optim.AdamW.step=measured_step
torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
try:
    mod.train(**config)
    torch.cuda.synchronize()
    report={'phase':phase,'status':'completed','elapsed_seconds':time.perf_counter()-start,'optimizer_steps_observed':len(times),'intervals_between_optimizer_steps_s':[b-a for a,b in zip(times,times[1:])],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'scope':'Engineering-only; intervals include instrumentation and occasional saves, not a full-training duration estimate'}
except Exception:
    import traceback
    report={'phase':phase,'status':'failed','error':traceback.format_exc(),'elapsed_seconds':time.perf_counter()-start};(P/(phase+'_report.json')).write_text(json.dumps(report,indent=2));raise
(P/(phase+'_report.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
