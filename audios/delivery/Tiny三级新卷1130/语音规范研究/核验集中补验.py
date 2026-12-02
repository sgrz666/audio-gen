import csv,hashlib,json,math,sys,wave
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent
base=p/'stability126'
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
jobs=read(p/'大卡集中补验126段.json')
rows=read(base/'tiny/播放时间线.json')
hashes={}
for line in (base/'hashes.txt').read_text(encoding='utf8').splitlines():
    digest,name=line.split('  ',1)
    hashes[name]=digest
assert set(hashes)=={'tiny/播放时间线.json','tiny/三音色样卷.wav','run.log','run_tiny_stability.py','大卡集中补验126段.json'}
for name,digest in hashes.items():
    assert hashlib.file_digest((base/name).open('rb'),'sha256').hexdigest()==digest,name
for name in ('run_tiny_stability.py','大卡集中补验126段.json'):
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==hashes[name]
assert len(jobs)==len(rows)==126
counts=Counter()
with wave.open(str(base/'tiny/三音色样卷.wav'),'rb') as w:
    sr=w.getframerate()
    assert w.getsampwidth()==2 and w.getnchannels()==1
    last=0
    for j,r in zip(jobs,rows):
        assert [r[k] for k in ('id','role','text','seed','variant')]==j
        start=round(sr*r['start']);n=round(sr*r['seconds'])
        assert last<=start and n>0 and start+n<=w.getnframes()
        assert r['fragments']>=1 and math.isfinite(r['wall_seconds']) and r['wall_seconds']>0
        w.setpos(start);data=w.readframes(n);assert len(data)==2*n and any(data)
        last=start+n;counts[(r['variant'],r['seed'],r['role'])]+=1
assert all(counts[('base',17,s)]==12 and counts[('adapted',29,s)]==15 and counts[('adapted',43,s)]==15 for s in 'ABC')
report={'segments':len(rows),'counts':{str(k):v for k,v in counts.items()},'speech_seconds':sum(r['seconds'] for r in rows),'generate_seconds':sum(r['wall_seconds'] for r in rows),'sha256':hashes}
(base/'本地验收.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print('126 verified',round(report['speech_seconds'],1),round(report['generate_seconds'],1))
