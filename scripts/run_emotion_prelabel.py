"""GPU acoustic emotion candidates; never convert predicted labels to training truth."""
import hashlib,json,math,os,random,shutil,time,traceback
from pathlib import Path
import numpy as np,torch
from funasr import AutoModel
R=Path('/root/autodl-tmp/hh2');I=Path('/root/autodl-fs/hh2/data/emotion_inputs');W=Path('/root/autodl-fs/hh2/models/emotion2vec__emotion2vec_plus_large')
O=R/'evaluation/emotion_prelabel';O.mkdir(exist_ok=True);S=Path('/root/autodl-fs/hh2/results/emotion_prelabel');S.mkdir(parents=True,exist_ok=True)
assert (W/'hh2_verified.json').exists()
rows=[json.loads(x) for x in (I/'manifest.jsonl').read_text().splitlines()]
ordered=sorted(rows,key=lambda x:x['duration_s']);pilot_ids={ordered[round(i*(len(ordered)-1)/99)]['sample_id'] for i in range(100)}
rows=sorted(rows,key=lambda x:(x['sample_id'] not in pilot_ids,x['sample_id']))
config={'source':json.loads((W/'hh2_source.json').read_text()),'input_manifest_sha256':hashlib.sha256((I/'manifest.jsonl').read_bytes()).hexdigest(),'device':'cuda:0','granularity':'utterance','extract_embedding':False,'purpose':'Acoustic emotion candidates only; no training labels approved; no text used to infer emotion','pilot':'100 length-stratified deterministic clips first','torch':torch.__version__,'samples':len(rows)}
(O/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2));shutil.copy2(O/'config.json',S/'config.json')
model=AutoModel(model=str(W),device='cuda:0',disable_update=True)
records=O/'candidates.jsonl';done=set();cache={}
if records.exists():
    for x in map(json.loads,records.read_text().splitlines()):
        done.add(x['sample_id'])
        if x['status']=='predicted_unverified':cache[x['input_sha256']]=x
start=time.perf_counter();new=0;consecutive=0;dur=0
for row in rows:
    if row['sample_id'] in done:continue
    rec={**row,'model_revision':config['source']['revision'],'human_review_status':'pending'};path=I/row['audio'];t=time.perf_counter()
    try:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['input_sha256']
        cached=cache.get(row['input_sha256'])
        if cached:rec.update(status='predicted_unverified',labels=cached['labels'],scores=cached['scores'],prediction=cached['prediction'],reused_exact_audio_from=cached['sample_id'])
        else:
            torch.cuda.synchronize();result=model.generate(str(path),granularity='utterance',extract_embedding=False,disable_pbar=True)
            torch.cuda.synchronize();assert len(result)==1
            labels=[str(x) for x in result[0]['labels']];scores=[float(x) for x in result[0]['scores']]
            assert len(labels)==len(scores)==9 and all(math.isfinite(x) for x in scores)
            rec.update(status='predicted_unverified',labels=labels,scores=scores,prediction=labels[int(np.argmax(scores))]);cache[row['input_sha256']]=rec
        consecutive=0
    except Exception:rec.update(status='failed',error=traceback.format_exc());consecutive+=1
    rec['processing_seconds']=time.perf_counter()-t
    with records.open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush()
    new+=1;dur+=row['duration_s'];done.add(row['sample_id'])
    if new%100==0 or len(done)==len(rows) or consecutive:
        status={'completed_records':len(done),'planned':len(rows),'new_records':new,'elapsed_seconds':time.perf_counter()-start,'processed_audio_seconds':dur,'consecutive_failures':consecutive,'labels_remain_unverified':True}
        (O/'status.json').write_text(json.dumps(status,indent=2));shutil.copy2(records,S/records.name);shutil.copy2(O/'status.json',S/'status.json');print(json.dumps(status),flush=True)
    if consecutive>=3:raise RuntimeError('Three consecutive failures; inspect before retry')
(O/'completed.json').write_text(json.dumps({'records':len(done),'quality':'candidate_only','time_unix':time.time()}));shutil.copy2(O/'completed.json',S/'completed.json')
