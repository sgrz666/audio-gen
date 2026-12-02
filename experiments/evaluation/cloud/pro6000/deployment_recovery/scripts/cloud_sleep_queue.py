"""Finite unattended development queue; never renew or shut down the instance."""
import datetime,json,os,signal,subprocess,time,shutil,hashlib
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');os.chdir(R)
P=R/'evaluation/expanded_20261113'
S=Path('/root/autodl-fs/hh2/results/expanded_20261113');S.mkdir(parents=True,exist_ok=True)
jobs=json.loads((P/'queue.json').read_text());history=[]
def checkpoint():
    for src in P.rglob('*'):
        if not src.is_file():continue
        dst=S/src.relative_to(P);dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists() or dst.stat().st_size!=src.stat().st_size or dst.stat().st_mtime_ns!=src.stat().st_mtime_ns:
            tmp=dst.with_name(dst.name+'.tmp');shutil.copy2(src,tmp);tmp.replace(dst)
def report(job,status):
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True,timeout=15).strip()
    except Exception as e:gpu=str(e)
    row={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'job':job,'status':status,'gpu':gpu,'completed_jobs':history,'hold_shutdown_until_user_resume':True,'automatic_renewal':False}
    (P/'queue_status.json').write_text(json.dumps(row,indent=2))
    with (P/'monitor.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True);checkpoint()
for job in jobs:
    if min(shutil.disk_usage(R).free,shutil.disk_usage(S).free)<3*1024**3:
        report(job['name'],'paused_low_disk');break
    log=P/(job['name']+'.log');start=time.monotonic()
    with log.open('ab') as f:
        proc=subprocess.Popen(['flock','-w','600','logs/gpu.lock',job['python'],'-u',job['script'],'1'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:
            if time.monotonic()-start>job['timeout_seconds']:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                break
            report(job['name'],'running');time.sleep(60)
    records=P/job['output']/'attempts.jsonl'
    rows=[json.loads(x) for x in records.read_text().splitlines()] if records.exists() else []
    history.append({'name':job['name'],'exit_code':proc.returncode,'generated':sum(x.get('runtime_status')=='generated' for x in rows),'failed':sum(x.get('runtime_status')=='failed' for x in rows),'seconds':time.monotonic()-start})
    report(job['name'],'finished' if proc.returncode==0 else 'failed_or_timeout_continue_next')
report(None,'queue_complete_no_shutdown')
receipt={str(f.relative_to(S)):hashlib.sha256(f.read_bytes()).hexdigest() for f in S.rglob('*') if f.is_file() and f.name!='sha256_receipt.json'}
(S/'sha256_receipt.json').write_text(json.dumps(receipt,indent=2))
