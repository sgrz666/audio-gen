"""Current-task handoff: wait for verified downloads, then run the frozen batch."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/monday';deadline=time.monotonic()+7200
while time.monotonic()<deadline:
    receipt=P/'weight_verification.json'
    try:entries=json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else []
    except json.JSONDecodeError:entries=[]
    byname={e['file']:e for e in entries if e.get('verified')}
    if {'model.safetensors','audiovae.pth'}<=byname.keys():
        for name in ['model.safetensors','audiovae.pth']:
            p=R/'models/VoxCPM2'/name;e=byname[name];assert p.stat().st_size==e['bytes']
            h=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
            assert h.hexdigest()==e['sha256']
        print('Both weights verified; starting frozen batch',flush=True)
        status=json.loads((P/'execution_status.json').read_text());status.update(stage='running_baseline',weights_verified=True)
        (P/'execution_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        result=subprocess.run([sys.executable,str(R/'scripts/run_monday_voxcpm.py')],cwd=R)
        status.update(stage='batch_process_finished' if result.returncode==0 else 'baseline_process_failed',batch_exit_code=result.returncode)
        (P/'execution_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        subprocess.run([sys.executable,str(R/'scripts/build_progress_deck.py')],cwd=R,check=True)
        raise SystemExit(result.returncode)
    time.sleep(10)
raise TimeoutError('Weights not verified within current task wait window; no synthesis started')
