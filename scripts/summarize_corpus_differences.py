"""Group ASR disagreements for review, never treat either transcript as truth."""
import collections,difflib,json,re,unicodedata
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'audit/training_readiness';rows=[json.loads(x) for x in (P/'candidate_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s or '') if c.isalnum()).lower()
results=[]
for x in rows:
 if x['asr_status']!='difference_needs_review':continue
 a,b=norm(x['text_original_unverified']),norm(x['asr_text_unverified']);changes=[{'kind':tag,'source_span':a[i:j],'asr_span':b[k:l]} for tag,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if tag!='equal']
 numeric=bool(re.search(r'[0-9A-Za-z]',x['text_original_unverified']))
 pronouns=bool(changes) and all(c['kind']=='replace' and set(c['source_span']+c['asr_span'])<=set('他她它') for c in changes)
 kind='pronoun_orthography_candidate' if pronouns else ('number_or_english_reference' if numeric else 'content_difference_candidate')
 results.append({'sample_id':x['sample_id'],'category':kind,'changes':changes,'source_text_unverified':x['text_original_unverified'],'asr_text_unverified':x['asr_text_unverified'],'provisional_cluster':x['provisional_cluster'],'candidate_filter_passed':x['candidate_technical_and_identity_filter'],'priority':'candidate_content_review' if x['candidate_technical_and_identity_filter'] and kind=='content_difference_candidate' else 'other_review','human_verdict':'pending'})
results.sort(key=lambda x:(x['priority']!='candidate_content_review',x['sample_id']))
(P/'asr_difference_details.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
s={'processed':sum(x['asr_status']!='not_processed' for x in rows),'differences':len(results),'categories':dict(collections.Counter(x['category'] for x in results)),'priority_candidate_content_review':sum(x['priority']=='candidate_content_review' for x in results),'scope':'Machine disagreements only. Categories aid review; no source transcript error rate or ASR CER claim.'};(P/'asr_difference_summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(s))
