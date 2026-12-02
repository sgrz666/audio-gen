"""Prepare draft corpus inventory. Never approve machine labels or freeze a training set."""
import collections,csv,difflib,hashlib,json,re,unicodedata
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'audit/training_readiness';O.mkdir(exist_ok=True)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s or '') if c.isalnum()).lower()
source=[json.loads(x) for x in (R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
anchors={x['sample_id']:x for x in csv.DictReader((R/'audit/speaker_verification/anchor_matches.csv').open(encoding='utf-8-sig'))}
clusters={x['sample_id']:x.get('distance_0.4') for x in csv.DictReader((R/'audit/speaker_verification/cluster_sensitivity.csv').open(encoding='utf-8-sig'))}
reviews={x['sample_id']:x for x in csv.DictReader((R/'audit/speaker_verification/review_decisions.csv').open(encoding='utf-8-sig'))}
asr={}
for p in sorted((R/'audit/corpus_asr').glob('transcripts_*.jsonl')):
 for line in p.read_text(encoding='utf-8').splitlines():
  try:x=json.loads(line)
  except ValueError:continue
  assert x['sample_id'] not in asr;asr[x['sample_id']]=x
emotion={}
p=R/'research/emotion_prelabel/candidates.jsonl'
if p.exists():
 for line in p.read_text(encoding='utf-8').splitlines():
  try:x=json.loads(line)
  except ValueError:continue
  emotion[x['sample_id']]=x
exam_level={x['exam_key']:x['level'] for x in source};split={}
for level in sorted(set(exam_level.values())):
 exams=sorted([e for e,l in exam_level.items() if l==level],key=lambda e:hashlib.sha256(('hh2-corpus-split-v1|'+e).encode()).hexdigest())
 for i,e in enumerate(exams):split[e]='test' if i==0 else ('validation' if i==1 else 'train')
protocol={'status':'draft_not_frozen','rule':'Within each level, SHA256(hh2-corpus-split-v1|exam_key) order: first test, second validation, rest train. No adaptation to model results.','exam_split':split,'near_text_rule':'Normalized alphanumeric texts >=12 chars, bigram Jaccard >=0.85; candidate leakage exclusion only, not proof of acoustic duplication.','approval':'Speaker identity, transcript, timing and controls remain unverified; no training manifest is released.'}
(O/'split_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
byhash=collections.defaultdict(list);bytext=collections.defaultdict(list)
for x in source:
 byhash[x['computed_sha256']].append(x['sample_id']);bytext[norm(x['text'])].append(x['sample_id'])
lookup={x['sample_id']:x for x in source};rank={'train':0,'validation':1,'test':2};excluded=collections.defaultdict(list);pairs=[]
def apply_group(ids,kind):
 parts={split[lookup[s]['exam_key']] for s in ids}
 if len(parts)<2:return
 hi=max(parts,key=rank.get)
 for s in ids:
  if split[lookup[s]['exam_key']]!=hi:excluded[s].append(kind)
for ids in byhash.values():
 apply_group(ids,'cross_split_exact_audio')
 if len(ids)>1:
  canonical=min(ids,key=lambda sid:(-rank[split[lookup[sid]['exam_key']]],sid))
  for sid in ids:
   if sid!=canonical and split[lookup[sid]['exam_key']]==split[lookup[canonical]['exam_key']]:excluded[sid].append('same_split_exact_audio_duplicate')
for t,ids in bytext.items():
 if len(t)>=12:apply_group(ids,'cross_split_exact_long_text')
texts=sorted(t for t in bytext if len(t)>=12);grams=[{t[i:i+2] for i in range(len(t)-1)} for t in texts];inv=collections.defaultdict(list)
for i,g in enumerate(grams):
 candidates=set(j for token in g for j in inv[token])
 for j in candidates:
  h=grams[j]
  if min(len(g),len(h))/max(len(g),len(h))<0.85:continue
  score=len(g&h)/len(g|h)
  if score>=0.85:
   ids=bytext[texts[i]]+bytext[texts[j]];parts={split[lookup[s]['exam_key']] for s in ids}
   if len(parts)>1:pairs.append({'text_a':texts[j],'text_b':texts[i],'bigram_jaccard':score,'sample_ids':ids});apply_group(ids,'cross_split_near_text_candidate')
 for token in g:inv[token].append(i)
(O/'near_text_cross_split.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf-8')
timing={}
tp=O/'timing_candidates.jsonl'
if tp.exists():timing={z['sample_id']:z for z in map(json.loads,tp.read_text(encoding='utf-8').splitlines())}
rows=[]
for x in source:
 sid=x['sample_id'];tm=timing.get(sid,{});a=asr.get(sid,{});e=emotion.get(sid,{});anchor=anchors.get(sid,{});rv=reviews.get(sid,{})
 st='not_processed' if not a else ('failed' if a['status']=='failed' else ('normalized_match_unverified' if norm(a.get('asr_text'))==norm(x['text']) else 'difference_needs_review'))
 blockers=['transcript_not_human_verified','boundaries_not_independently_verified','split_not_frozen']
 if not rv.get('confirmed_speaker_id'):blockers.append('speaker_identity_not_confirmed')
 if x['checks']:blockers.append('technical_flags')
 if tm.get('alignment_flags'):blockers.extend('timing_'+f for f in tm['alignment_flags'])
 if excluded[sid]:blockers.extend(sorted(set(excluded[sid])))
 if st!='normalized_match_unverified':blockers.append('asr_'+st)
 eligible=3<=x['decoded_duration_s']<=15 and not x['checks'] and anchor.get('screening_status')=='provisional_match' and clusters.get(sid) is not None and not excluded[sid]
 duration=x.get('speech_end_in_clip_s',0)-x.get('speech_start_in_clip_s',0)
 chinese=len(re.findall(r'[\u4e00-\u9fff]',x['text']))
 rows.append({'sample_id':sid,'exam_key':x['exam_key'],'level':x['level'],'question_no':x.get('question_no'),'utterance_no':x.get('utterance_no'),'part':x.get('part'),'source_archive':x['archive'],'source_audio_path':x['audio_path'],'original_role_label':x.get('role'),'original_speaker_label':x.get('global_speaker_id'),'text_original_unverified':x['text'],'original_audio_sha256':x['computed_sha256'],'duration_s':x['decoded_duration_s'],'provisional_cluster':clusters.get(sid),'anchor_status':anchor.get('screening_status'),'confirmed_speaker_id':rv.get('confirmed_speaker_id',''),'draft_split':split[x['exam_key']],'candidate_technical_and_identity_filter':eligible,'asr_status':st,'asr_text_unverified':a.get('asr_text'),'emotion_status':e.get('status','not_processed'),'emotion_prediction_unverified':e.get('prediction'),'emotion_labels':e.get('labels'),'emotion_scores':e.get('scores'),'source_boundary_span_s_unverified':duration,'han_characters_only_per_minute_proxy':chinese/duration*60 if duration>0 else None,'speed_is_acceptance_measure':False,'technical_flags':x['checks'],'timing_flags':tm.get('alignment_flags',['not_processed']),'asr_review_category':('number_or_english_reference' if re.search(r'[0-9A-Za-z]',x['text']) else 'text_content') if st=='difference_needs_review' else st,'blockers':blockers,'training_ready':False})
(O/'candidate_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
summary={'total':len(rows),'asr_status':dict(collections.Counter(x['asr_status'] for x in rows)),'emotion_status':dict(collections.Counter(x['emotion_status'] for x in rows)),'emotion_predictions_unverified':dict(collections.Counter(x['emotion_prediction_unverified'] for x in rows)),'draft_split_records':dict(collections.Counter(x['draft_split'] for x in rows)),'cross_split_excluded_records':len([s for s,v in excluded.items() if any(reason.startswith('cross_split') for reason in v)]),'same_split_exact_audio_excluded_records':sum('same_split_exact_audio_duplicate' in v for v in excluded.values()),'cross_split_near_text_pairs':len(pairs),'training_ready':0,'identity_confirmed_rows':sum(bool(x['confirmed_speaker_id']) for x in rows),'candidate_inventory':[]}
for cid in sorted({x['provisional_cluster'] for x in rows if x['provisional_cluster'] is not None}):
 for part in ['train','validation','test']:
  q=[x for x in rows if x['provisional_cluster']==cid and x['draft_split']==part and x['candidate_technical_and_identity_filter']];summary['candidate_inventory'].append({'cluster':cid,'split':part,'clips_before_manual_review':len(q),'minutes_before_manual_review':sum(x['duration_s'] for x in q)/60,'asr_match_unverified':sum(x['asr_status']=='normalized_match_unverified' for x in q)})
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
with (O/'review_queue.csv').open('w',encoding='utf-8-sig',newline='') as f:
 fields=['sample_id','exam_key','provisional_cluster','draft_split','text_original_unverified','asr_text_unverified','asr_status','emotion_prediction_unverified','blockers'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
print(json.dumps({k:v for k,v in summary.items() if k!='candidate_inventory'},ensure_ascii=True))
