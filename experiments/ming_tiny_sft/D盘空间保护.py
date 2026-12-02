"""Pause this backup's local writers at 40 GiB; resume with 50 GiB free."""
import json,os,shutil,time
from pathlib import Path
import psutil
base=Path(__file__).resolve().parent
targets={"流式归档.py","最终核对并关机.py","归档覆盖核验.py","备份模型内项目增量.py","滚动保全新增实验.py","验证新训练成果可恢复.py"}
held={}
status=base/"D盘空间监测.json"
while not (base/"关机后连接核实.json").exists() or held:
    free=shutil.disk_usage(base).free
    if free<40*2**30:
        for proc in psutil.process_iter(["name","cmdline"]):
            try:
                if proc.pid in held or (proc.info["name"] or "").lower()!="python.exe":continue
                args=proc.info["cmdline"] or []
                if not any(Path(proc.cwd(),a).resolve()==base/Path(a).name for a in args[1:] if Path(a).name in targets):continue
                proc.suspend();held[proc.pid]=proc
            except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):continue
    elif free>=50*2**30:
        for pid,proc in list(held.items()):
            if proc.is_running():proc.resume()
            del held[pid]
    state=dict(checked=time.strftime("%Y-%m-%d %H:%M:%S"),free_bytes=free,pause_below_gib=40,resume_above_gib=50,paused=list(held))
    staged=status.with_suffix(".tmp");staged.write_text(json.dumps(state,indent=2),encoding="utf8");os.replace(staged,status)
    time.sleep(5)
