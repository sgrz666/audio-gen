"""Per-task telemetry, not an autonomous repair agent or a message sender."""
import datetime,json,shutil,subprocess,time
from pathlib import Path
root=Path('/root/autodl-tmp/hh2');logs=root/'logs';idle_since=None
while True:
    try:
        now=time.time()
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()
        util,mem=[int(v.strip()) for v in gpu.split(',')]
        idle_since=(idle_since or now) if mem==0 else None
        processes=subprocess.check_output(['ps','-eo','pid,etime,args'],text=True)
        active=[p for p in processes.splitlines() if '/hh2/' in p and any(s in p for s in ['run_cloud','inference.py','cloud_prefetch','cloud_modelscope','uv sync']) and 'ps -eo' not in p]
        alerts=[]
        if idle_since and now-idle_since>=600: alerts.append('GPU_NO_COMPUTE_PROCESS_10_MIN')
        if shutil.disk_usage(root).free<5e9: alerts.append('INSTANCE_DISK_LOW')
        if shutil.disk_usage('/root/autodl-fs').free<10e9: alerts.append('SHARED_DISK_LOW')
        per_log=[]
        for path in logs.glob('*.log'):
            st=path.stat()
            with path.open('rb') as f:
                f.seek(max(0,st.st_size-4096));tail=f.read().decode(errors='replace')
            failed=any(s in tail for s in ['Traceback (most recent call last)','error: Failed','CalledProcessError','Timeout (1800s)'])
            per_log.append({'name':path.name,'bytes':st.st_size,'age_s':round(now-st.st_mtime),'failure_in_tail':failed})
        row={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':gpu,'idle_seconds':round(now-idle_since) if idle_since else 0,'alerts':alerts,'processes':active,'logs':per_log,'boundary':'Historical failures retained; log age alone does not prove a running task stalled. Requires agent triage; does not send chat messages or repair tasks.'}
        (logs/'task_monitor_latest.json').write_text(json.dumps(row,indent=2))
        with (logs/'task_monitor_history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    except Exception as exc:
        with (logs/'task_monitor_errors.txt').open('a') as f:f.write(str(exc)+'\n')
    time.sleep(60)
