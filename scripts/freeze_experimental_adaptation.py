"""Freeze automatic-filter adaptation experiment, explicitly not human-approved corpus."""
import json,hashlib,math,csv,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'research/experimental_adaptation_20261113';O.mkdir(exist_ok=True)
rows=[json.loads(x) for x in (R/'audit/training_readiness/candidate_manifest.jsonl').read_text(encoding='utf-8').splitlines()];inputs={x['sample_id']:x for x in map(json.loads,(R/'audit/emotion_inputs/manifest.jsonl').read_text(encoding='utf-8').splitlines())};anchors={x['sample_id']:x for x in csv.DictReader((R/'audit/speaker_verification/anchor_matches.csv').open(encoding='utf-8-sig'))}
protocol={'version':'automatic-filter-adaptation-v1','frozen_at':datetime.datetime.now().astimezone().isoformat(),'purpose':'User-authorized experimental adaptation of all practically trainable shortlisted models; compare pre/post, not final identity or quality approval.','identity_status':'Three provisional CAM++ clusters, not confirmed identities','selection':'Existing provisional_match, 3–15sec, technical checks pass, exact and cross-exam duplicate quarantine, independent ASR normalized match, no timing flags. Original transcript retained.','split_protocol':json.loads((R/'audit/training_readiness/split_protocol.json').read_text(encoding='utf-8')),'training_seed':20261113,'inference_seeds':[17,29,43],'training_exposure_target_epochs':10,'checkpoint_selection':'Minimum fixed validation loss among saved candidates for each model; losses not comparable across architectures. Test samples are not used for checkpoint selection.','quality_metrics':'ASR differences, source/within-voice speaker cosine, acoustic noise/naturalness proxies, timing/termination, same conditions before/after; proxies not human MOS.','human_approved':False,'production_ready':False,'models':{},'clusters':{}}
all_rows=[]
def balanced(q,limit):
 groups={}
 for x in q:groups.setdefault(x['exam_key'],[]).append(x)
 for g in groups.values():g.sort(key=lambda x:hashlib.sha256(('adapt-eval-v1|'+x['sample_id']).encode()).hexdigest())
 out=[]
 while len(out)<limit and any(groups.values()):
  for e in sorted(groups):
   if groups[e] and len(out)<limit:out.append(groups[e].pop(0))
 return out
for c in ['0','1','2']:
 selected=[x for x in rows if x['provisional_cluster']==c and x['candidate_technical_and_identity_filter'] and x['asr_status']=='normalized_match_unverified' and not x['timing_flags']]
 parts={s:[x for x in selected if x['draft_split']==s] for s in ['train','validation','test']};parts['validation']=balanced(parts['validation'],20);parts['test']=balanced(parts['test'],20)
 info={}
 for split,q in parts.items():
  assert q
  records=[]
  for x in q:
   i=inputs[x['sample_id']];row={'sample_id':x['sample_id'],'cluster':c,'split':split,'exam_key':x['exam_key'],'level':x['level'],'text':x['text_original_unverified'],'audio':'/root/autodl-tmp/hh2/data/experimental_adaptation/audio/'+x['sample_id']+'.wav','input_sha256':i['input_sha256'],'duration_s':i['duration_s'],'dataset_id':0,'human_approved':False};records.append(row);all_rows.append(row)
  p=O/f'cluster_{c}_{split}.jsonl';p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf-8');info[split]={'records':len(q),'minutes':sum(x['duration_s'] for x in q)/60,'manifest_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'exam_keys':sorted({x['exam_key'] for x in q})}
 candidates=[x for x in parts['train'] if 8<=x['duration_s']<=13] or parts['train'];ref=max(candidates,key=lambda x:(float(anchors[x['sample_id']]['similarity']),x['sample_id']))
 info['reference']={'sample_id':ref['sample_id'],'text':ref['text_original_unverified'],'input_sha256':inputs[ref['sample_id']]['input_sha256'],'source':'training split only; provisional identity'};n=len(parts['train']);steps=math.ceil(n*10/16);info['voxcpm_steps']=steps;info['effective_epochs']=steps*16/n
 protocol['clusters'][c]=info
(O/'all_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in all_rows),encoding='utf-8')
protocol['models']['voxcpm2']={'official_code_commit':'19b6bf7590025418821a86dcb817504e0ad7e5df','batch_size':2,'grad_accum_steps':8,'lora_rank':32,'lora_alpha':32,'learning_rate':1e-4,'lora_modules':['LM','DiT'],'projection_lora':False,'saved_candidates':'approximately 2.5,5,7.5,10 epochs, plus startup checkpoint; final selected only by fixed20-utterance validation'}
p=O/'protocol.json';assert not p.exists(),'Protocol already frozen; create separate version for changes';p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8');(O/'protocol.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest());print(json.dumps(protocol['clusters'],ensure_ascii=True))
