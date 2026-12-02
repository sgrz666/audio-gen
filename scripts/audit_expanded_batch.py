"""Audit file integrity and full-utterance runtime; not a quality ranking."""
import hashlib,json,math,statistics,wave
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/expanded_20261113'
def stats(v):
    v=sorted(v)
    return {'median':statistics.median(v),'p95_nearest_rank':v[math.ceil(.95*len(v))-1],'max':max(v)} if v else None
protocol=json.loads((P/'protocol.json').read_text(encoding='utf-8'));raw=(P/'cases.jsonl').read_bytes()
assert hashlib.sha256(raw).hexdigest()==protocol['case_sha256']
expected={(json.loads(x)['case_id'],s) for x in raw.decode().splitlines() for s in protocol['seeds']}
summary={'scope':'Development only; same reference1. Full-utterance runtime, not first PCM or end-to-end latency; quality pending. Background backup may contend for IO.','models':{}}
for job in json.loads((P/'queue.json').read_text(encoding='utf-8')):
    d=P/job['output'];rows=[json.loads(x) for x in (d/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    keys=[(r['case_id'],r['seed']) for r in rows];assert len(keys)==len(set(keys))
    good=[];channels=set();rates=set();errors=[]
    for r in rows:
        if r['runtime_status']!='generated':continue
        try:
            f=d/r['audio'];assert hashlib.sha256(f.read_bytes()).hexdigest()==r['audio_sha256']
            with wave.open(str(f)) as w:
                assert w.getnframes()>0 and w.getsampwidth()==2
                duration=w.getnframes()/w.getframerate();assert abs(duration-r['duration_s'])<.001
                channels.add(w.getnchannels());rates.add(w.getframerate())
            good.append(r)
        except Exception as e:errors.append({'audio':r['audio'],'error':repr(e)})
    rtfs=[r['generation_seconds']/r['duration_s'] for r in good]
    summary['models'][job['name']]={'planned':len(expected),'attempts':len(rows),'verified_wavs':len(good),'missing':sorted(expected-set(keys)),'unexpected':sorted(set(keys)-expected),'runtime_failed':sum(r['runtime_status']=='failed' for r in rows),'integrity_errors':errors,'channels':sorted(channels),'sample_rates':sorted(rates),'generation_seconds':stats([r['generation_seconds'] for r in good]),'rtf':stats(rtfs),'rtf_gt_1':sum(v>1 for v in rtfs),'peak_allocated_GiB':max((r.get('peak_cuda_bytes',0) for r in good),default=0)/1024**3}
(P/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
