"""Validate machine timing candidates; no precision/accuracy claims without reference annotations."""
import collections,json,math,re,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'audit/training_readiness';P=R/'evaluation/cloud/pro6000/evaluation';raw=[json.loads(x) for x in (P/'corpus_alignment/alignments.jsonl').read_text(encoding='utf-8').splitlines()];vad={}
vp=P/'corpus_vad/vad.jsonl'
if vp.exists():vad={x['sample_id']:x for x in map(json.loads,vp.read_text(encoding='utf-8').splitlines())}
rows=[]
for x in raw:
 flags=[];res=x.get('result',[]);r=res[0] if len(res)==1 else {};ts=r.get('timestamp',[]);tokens=r.get('text','').split();d=x['duration_s'];v=vad.get(x['sample_id'],{});vr=v.get('result',[]);vs=vr[0].get('value',[]) if len(vr)==1 else []
 if x['status']=='failed':flags.append('alignment_runtime_failed')
 if not ts:flags.append('empty_timestamps')
 if len(tokens)!=len(ts):flags.append('token_timestamp_count_mismatch')
 if re.search(r'[A-Za-z0-9]',x['text']):flags.append('spoken_number_or_english_normalization_unverified')
 valid=True;previous=-1
 for ab in ts:
  if len(ab)!=2 or not all(isinstance(z,(int,float)) and math.isfinite(z) for z in ab):flags.append('malformed_interval');valid=False;continue
  a,b=ab
  if a<0 or b<a or b>d*1000+20:flags.append('timestamp_outside_audio_or_reversed');valid=False
  if a<previous:flags.append('overlapping_or_nonmonotonic_timestamps');valid=False
  previous=b
 if not v:flags.append('vad_not_processed')
 elif not vs:flags.append('no_vad_speech')
 vad_valid=True;previous=-1
 for a,b in vs:
  if a<0 or b<a or b>d*1000+20 or a<previous:flags.append('invalid_vad_interval');vad_valid=False
  previous=b
 gaps=[{'after_token_index':i,'duration_ms':ts[i+1][0]-ts[i][1]} for i in range(len(ts)-1) if valid and ts[i+1][0]>ts[i][1]]
 clean_han=bool(re.fullmatch(r'[\u4e00-\u9fff\s，。！？、：；“”‘’（）…—,.!?;:]+',x['text']))
 span=(ts[-1][1]-ts[0][0])/1000 if valid and ts else None
 cpm=len(tokens)/span*60 if clean_han and len(tokens)==len(ts) and span and not any(len(t)!=1 for t in tokens) else None
 row={'sample_id':x['sample_id'],'alignment_flags':sorted(set(flags)),'source_text_unverified':x['text'],'alignment_tokens':tokens,'alignment_timestamps_ms':ts,'word_boundary_gap_candidates':gaps,'timestamp_span_s':span,'aligned_token_cpm_candidate':cpm,'vad_intervals_ms':vs,'vad_active_seconds':sum(b-a for a,b in vs)/1000 if vad_valid and vs else None,'vad_span_seconds':(vs[-1][1]-vs[0][0])/1000 if vad_valid and vs else None,'source_boundary_start_s':x['source_boundary_start_s'],'source_boundary_end_s':x['source_boundary_end_s'],'training_ready':False,'intonation_text_candidate':'question' if '?' in x['text'] or '？' in x['text'] else ('exclamation' if '!' in x['text'] or '！' in x['text'] else 'statement_or_unspecified'),'actual_intonation_verified':False,'acceptance_speed_measurement':False}
 rows.append(row)
(O/'timing_candidates.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
s={'records':len(rows),'flags':dict(collections.Counter(f for x in rows for f in x['alignment_flags'])),'candidate_cpm_available':sum(x['aligned_token_cpm_candidate'] is not None for x in rows),'vad_records':len(vad),'scope':'Timing and speech activity candidates only. Alignment gaps are not proven silence; VAD segments do not resolve every internal pause; no 5% speed accuracy claim.'}
(O/'timing_summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(s))
