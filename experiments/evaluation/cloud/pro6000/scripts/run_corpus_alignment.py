"""GPU timestamp candidates against unverified source text; never proof of correctness."""
import hashlib,json,math,os,shutil,time,traceback
from pathlib import Path
from funasr import AutoModel
import torch
R=Path('/root/autodl-tmp/hh2');I=Path('/root/autodl-fs/hh2/data/emotion_inputs');W=Path('/root/autodl-fs/hh2/models/funasr__fa-zh');O=R/'evaluation/corpus_alignment';O.mkdir(exist_ok=True);S=Path('/root/autodl-fs/hh2/results/corpus_alignment');S.mkdir(exist_ok=True,parents=True)
for _ in range(180):
 if (W/'hh2_verified.json').exists():break
 time.sleep(10)
else:raise RuntimeError('Model download/verification deadline exceeded')
rows=[json.loads(x) for x in (I/'manifest.jsonl').read_text().splitlines()];text={x['sample_id']:x for x in map(json.loads,Path('/root/autodl-fs/hh2/data/text_manifest.jsonl').read_text().splitlines())}
config={'source':json.loads((W/'hh2_source.json').read_text()),'text_manifest_sha256':hashlib.sha256(Path('/root/autodl-fs/hh2/data/text_manifest.jsonl').read_bytes()).hexdigest(),'audio_manifest_sha256':hashlib.sha256((I/'manifest.jsonl').read_bytes()).hexdigest(),'device':'cuda:0','data_type':['sound','text'],'purpose':'Candidate timestamps against unverified source text; alignment success does not validate transcript or boundaries.'}
(O/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2));shutil.copy2(O/'config.json',S/'config.json')
model=AutoModel(model=str(W),device='cuda:0',disable_update=True)
out=O/'alignments.jsonl';done=set();cache={}
if out.exists():
 for x in map(json.loads,out.read_text().splitlines()):
  done.add(x['sample_id'])
  if x['status']=='aligned_unverified':cache[(x['input_sha256'],x['text'])]=x['result']
start=time.perf_counter();new=0;failures=0;consecutive=0
for row in rows:
 sid=row['sample_id']
 if sid in done:continue
 txt=text[sid]['text'];record={'sample_id':sid,'input_sha256':row['input_sha256'],'text':txt,'duration_s':row['duration_s'],'source_boundary_start_s':text[sid]['source_start'],'source_boundary_end_s':text[sid]['source_end'],'training_ready':False,'human_review_status':'pending'};t=time.perf_counter()
 try:
  p=I/row['audio'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['input_sha256'];key=(row['input_sha256'],txt)
  if key in cache:result=cache[key]
  else:
   tf=O/'current_input.txt';tf.write_text(txt);result=model.generate(input=(str(p),str(tf)),data_type=('sound','text'),disable_pbar=True);torch.cuda.synchronize();cache[key]=result
  record.update(status='aligned_unverified',result=result)
  if new<3:print('SAMPLE_RESULT',json.dumps(record,ensure_ascii=False),flush=True)
  consecutive=0
 except Exception:record.update(status='failed',error=traceback.format_exc());failures+=1;consecutive+=1
 record['processing_seconds']=time.perf_counter()-t
 with out.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
 done.add(sid);new+=1
 if new%100==0 or len(done)==len(rows) or consecutive:
  status={'records':len(done),'planned':len(rows),'new_failures':failures,'consecutive_failures':consecutive,'elapsed_seconds':time.perf_counter()-start};(O/'status.json').write_text(json.dumps(status,indent=2));shutil.copy2(out,S/out.name);shutil.copy2(O/'status.json',S/'status.json');print(json.dumps(status),flush=True)
 if consecutive>=3:raise RuntimeError('3 consecutive alignment failures; stop for investigation')
(O/'completed.json').write_text(json.dumps({'records':len(done),'new_failures':failures,'time_unix':time.time()}));shutil.copy2(O/'completed.json',S/'completed.json')
