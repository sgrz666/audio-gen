"""Summarize recorded attempts; WAV validity is not perceptual quality."""
import csv,hashlib,html,json,statistics,wave,datetime,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='evaluation/monday/voxcpm2');args=parser.parse_args()
O=(R/args.run_dir).resolve();assert O.is_relative_to(R)
p=O/'attempts.jsonl'
if not p.exists():raise SystemExit('No actual attempts yet; no results generated')
rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
protocol=json.loads((O.parent/'protocol.json').read_text(encoding='utf-8'))
case_bytes=(O.parent/'cases.jsonl').read_bytes()
assert hashlib.sha256(case_bytes).hexdigest()==protocol['case_sha256']
case_text={r['case_id']:r['text'] for r in map(json.loads,case_bytes.decode('utf-8').splitlines())}
for r in rows:assert r['text']==case_text[r['case_id']],'Recorded text differs from frozen text'
expected={(c,s) for c in protocol['case_ids'] for s in protocol['seeds']}
observed=[(r['case_id'],r['seed']) for r in rows]
assert len(observed)==len(set(observed)) and set(observed)<=expected
times=[];rtfs=[];cards=[];reviews=[];failures=[]
for r in rows:
    if r['runtime_status']=='generated':
        wav=O/r['audio'];assert hashlib.sha256(wav.read_bytes()).hexdigest()==r['audio_sha256']
        with wave.open(str(wav)) as w:
            expected_rate=json.loads((O/'load.json').read_text(encoding='utf-8'))['sample_rate']
            assert w.getnframes()>0 and w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==expected_rate
            duration=w.getnframes()/w.getframerate()
        assert abs(duration-r['duration_s'])<1e-4
        times.append(r['generation_seconds']);rtfs.append(r['generation_seconds']/duration)
        cards.append('<article><h2>'+html.escape(r['case_id'])+' · seed '+str(r['seed'])+'</h2><p>'+html.escape(r['text'])+'</p><audio controls preload="none" src="'+html.escape(r['audio'])+'"></audio><p>运行成功，质量待审核</p></article>')
    else:
        failures.append({'case_id':r['case_id'],'seed':r['seed'],'error':r['error']})
        cards.append('<article><h2>'+html.escape(r['case_id'])+' · seed '+str(r['seed'])+'</h2><p>运行失败</p><pre>'+html.escape(r['error'])+'</pre></article>')
    reviews.append({'case_id':r['case_id'],'seed':r['seed'],'runtime_status':r['runtime_status'],'content_correct':'','pronunciation_issues':'','naturalness_notes':'','reviewer':'','reviewed_at':''})
review=O/'quality_review.csv'
if review.exists():
    with review.open(encoding='utf-8-sig',newline='') as f:
        existing=list(csv.DictReader(f))
    reviewed_keys={(r['case_id'],int(r['seed'])) for r in existing}
    additions=[r for r in reviews if (r['case_id'],r['seed']) not in reviewed_keys]
    if additions:
        with review.open('a',encoding='utf-8',newline='') as f:
            csv.DictWriter(f,fieldnames=list(reviews[0])).writerows(additions)
else:
    with review.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(reviews[0]));w.writeheader();w.writerows(reviews)
summary={'planned':len(expected),'attempted':len(rows),'missing':len(expected-set(observed)),'generated_and_wav_verified':len(times),'runtime_failed':len(failures),'median_generation_seconds':statistics.median(times) if times else None,'median_rtf':statistics.median(rtfs) if rtfs else None,'rtf_scope':'generation only, model loading and file writing excluded; first generation may include warm-up','quality_evaluation':'pending; no MOS or pronunciation accuracy measured'}
summary['success_rate_boundary']='API invocation success only; installed default retry_badcase=True may retry internally. First-pass synthesis success not measured; timing includes internal retries.'
if O.name!='voxcpm2':summary['success_rate_boundary']='API invocation success only; consult model protocol for internal decoding behavior.'
summary['snapshot_at']=datetime.datetime.now().astimezone().isoformat()
feedback=O/'human_review_feedback.json'
confirmed=json.loads(feedback.read_text(encoding='utf-8'))['feedback'] if feedback.exists() else []
summary['user_confirmed_issue_clips']=len(confirmed)
review_data=json.loads(feedback.read_text(encoding='utf-8')) if feedback.exists() else {}
summary['human_reviewed_clips']=review_data.get('reviewed_clip_count',len(confirmed))
summary['quality_evaluation']=f"User reviewed {summary['human_reviewed_clips']} clips; {len(confirmed)} content-error clips reported; single non-blind reviewer, no MOS or population error-rate claim"
summary['batch_complete']=not bool(expected-set(observed))
summary['first_successful_call_seconds']=times[0] if times else None
summary['subsequent_successful_calls_median_seconds']=statistics.median(times[1:]) if len(times)>1 else None
summary['generation_seconds_range']=[min(times),max(times)] if times else None
summary['total_generated_duration_seconds']=sum(r['duration_s'] for r in rows if r['runtime_status']=='generated')
summary['aggregate_rtf']=sum(times)/summary['total_generated_duration_seconds'] if times else None
(O/'runtime_table.csv').write_text('',encoding='utf-8-sig')
with (O/'runtime_table.csv').open('a',encoding='utf-8',newline='') as f:
    fields=['case_id','seed','runtime_status','duration_s','generation_seconds','rtf','peak_cuda_bytes']
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for r in rows:
        item={k:r.get(k,'') for k in fields};item['rtf']=r['generation_seconds']/r['duration_s'] if r['runtime_status']=='generated' else ''
        writer.writerow(item)
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'failures.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>固定开发样音</title><style>body{max-width:950px;margin:auto;font-family:sans-serif}article{border-top:1px solid #ccc;padding:15px}audio{width:100%}pre{white-space:pre-wrap}</style><h1>固定开发集：全部尝试</h1><p>原生 TTS，无参考音频。未完成质量审核；不代表定制身份或控制能力验收。</p><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
