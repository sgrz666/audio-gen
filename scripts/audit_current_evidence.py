"""Reconcile current artifact counts and receipts; never infer subjective quality."""
import collections,hashlib,json,datetime,wave
from pathlib import Path
R=Path(__file__).resolve().parents[1];findings=[]
def read(p):return json.loads((R/p).read_text(encoding='utf-8'))
def record(name,ok,evidence,scope):findings.append({'claim':name,'status':'supported' if ok else 'failed','evidence':evidence,'scope':scope})
for kind,key in [('emotion_prelabel','candidates'),('corpus_alignment','alignments'),('corpus_vad','vad')]:
 p=R/f'evaluation/cloud/pro6000/evaluation/{kind}';rows=[json.loads(x) for x in (p/f'{key}.jsonl').read_text(encoding='utf-8').splitlines()];rec=json.loads((p/'local_backup_verified.json').read_text());a=R/f'evaluation/cloud/pro6000/snapshots/{kind}_final.tar.gz';h=hashlib.sha256(a.read_bytes()).hexdigest()
 record(kind+' full batch backed up',len(rows)==len({x['sample_id'] for x in rows})==7046 and rec['sha256']==h and all(x['status']!='failed' for x in rows),str(p.relative_to(R)),'Runtime completion and file integrity only; all human quality labels unverified.')
 for x in json.loads((p/'backup_manifest.json').read_text()):
  f=R/'evaluation/cloud/pro6000'/x['path'];assert f.stat().st_size==x['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256']
ready=read('audit/training_readiness/summary.json');record('No unverified formal training release',ready['training_ready']==0,'audit/training_readiness/summary.json','Human identity/text/control review incomplete; not a quality failure rate.')
ev=read('evaluation/cloud/pro6000/evaluation/expanded_20261113/audit_summary.json');record('Expanded six-model 1080 outputs',len(ev['models'])==6 and sum(x['verified_wavs'] for x in ev['models'].values())==1080,'evaluation/cloud/pro6000/evaluation/expanded_20261113/audit_summary.json','Prior hash audit summary reused; no repeated subjective listening claim.')
human=read('evaluation/cloud/pro6000/evaluation/expanded_20261113/human_review_summary.json');record('Targeted human feedback denominator',human['reviewed']==10 and human['content_correct']+human['content_incorrect']==10,'evaluation/cloud/pro6000/evaluation/expanded_20261113/human_review_summary.json','10 targeted examples, not a representative error rate over 1080.')
d=read('evaluation/cloud/pro6000/evaluation/ming_diagnostic_20261113/summary.json');record('Ming paired diagnostics132',sum(x['generated'] for x in d['conditions'].values())==132 and d['conditions']['clone_raw']['identical_sha_to_original']==33,'evaluation/cloud/pro6000/evaluation/ming_diagnostic_20261113/summary.json','Does not establish a quality fix; builtin ASR match is not human approval.')
p=R/'app/examples/archived_exam_demo.wav';r=read('app/examples/archived_exam_demo.receipt.json')
with wave.open(str(p)) as w:ok=w.getnframes()==r['frames']==1038720 and w.getframerate()==48000
record('Archived composition demonstration',ok and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],'app/examples/archived_exam_demo.receipt.json','21.64 seconds from3 archived segments/5 playback occurrences; one development voice, no fresh generation.')
asrfiles=list((R/'audit/corpus_asr').glob('transcripts_*.jsonl'));asr=[]
for p in asrfiles:
 for line in p.read_text(encoding='utf-8').splitlines():
  try:asr.append(json.loads(line))
  except ValueError:pass
record('ASR shard uniqueness',len(asr)==len({x['sample_id'] for x in asr}),'audit/corpus_asr/transcripts_*.jsonl','Running batch may be incomplete; snapshot count is not completion.')
report={'mode':'claim-audit+numeric-audit','updated':datetime.datetime.now().astimezone().isoformat(),'findings':findings,'asr_snapshot':{'records':len(asr),'failures':sum(x['status']=='failed' for x in asr),'planned':7046},'unverified_scope':['Target speaker identities','Transcript correctness','Emotion and intonation quality','Final independent split','Formal fine-tuning benefit','Production end-to-end latency and stability'],'failed_findings':sum(x['status']=='failed' for x in findings)}
(R/'research/integrity_audit_20261113.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'checks':len(findings),'failed_findings':report['failed_findings'],'asr_snapshot':report['asr_snapshot']}));assert report['failed_findings']==0
