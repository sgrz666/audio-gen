"""Use only a verified snapshot, then screen with CPU ASR; never touch CUDA."""
import concurrent.futures,json,subprocess,sys,tarfile,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R/'evaluation/cloud/pro6000';snap=B/'snapshots/evidence_20261113T123305Z.tar.gz'
deadline=time.monotonic()+1800
while not snap.exists() or not snap.with_suffix('.verified.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Verified backup did not arrive')
    time.sleep(10)
if '--skip-extract' not in sys.argv:
    with tarfile.open(snap) as archive:
        for member in archive:
            if not member.name.startswith('evaluation/expanded_20261113/') or not member.isfile():continue
            dest=(B/member.name).resolve();assert dest.is_relative_to(B.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(archive.extractfile(member).read())
P=B/'evaluation/expanded_20261113'
(P/'audit_summary.json').write_bytes((R/'evaluation/expanded_20261113/audit_summary.json').read_bytes())
subprocess.run([sys.executable,str(R/'scripts/build_expanded_review.py')],check=True)
jobs=json.loads((P/'queue.json').read_text(encoding='utf-8'))
def screen(job):
    d=P/job['output'];rel=str(d.relative_to(R));log=d/'local_asr.log'
    with log.open('w',encoding='utf-8') as f:
        rc=subprocess.run([sys.executable,str(R/'scripts/transcribe_expanded_audio.py'),'--model-dir',str(R/'models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'),'--run-dir',rel],stdout=f,stderr=subprocess.STDOUT).returncode
        if rc==0:rc=subprocess.run([sys.executable,str(R/'scripts/build_asr_screening.py'),'--run-dir',rel],stdout=f,stderr=subprocess.STDOUT).returncode
    return {'model':job['name'],'exit_code':rc,'log':str(log)}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(screen,jobs))
(P/'local_screening_status.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)
