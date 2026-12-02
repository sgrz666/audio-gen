"""Run prepared candidates serially as their verified downloads become ready."""
import datetime
import json
from pathlib import Path
import subprocess
import time

root=Path('/root/autodl-tmp/hh2')
shared=Path('/root/autodl-fs/hh2')
queue={
    'm5_custom': ('env-m5', ['ASLP-lab__M5-TTS-50M-CustomVoice','ASLP-lab__M5-TTS-Audio-Tokenizer'], 'm5_environment.txt'),
    'moss_realtime': ('env-moss', ['OpenMOSS-Team__MOSS-TTS-Realtime','OpenMOSS-Team__MOSS-Audio-Tokenizer'], 'moss_environment.txt'),
}
states={k:'waiting_for_verified_download_and_environment' for k in queue}
deadline=time.monotonic()+6*3600
while time.monotonic()<deadline and any(v.startswith('waiting') for v in states.values()):
    for name,(env,models,freeze) in queue.items():
        if not states[name].startswith('waiting'):
            continue
        ready=(root/'logs'/freeze).exists() and all((shared/'models'/m/'hh2_verified.json').exists() for m in models)
        if not ready:
            continue
        states[name]='running'
        (root/'logs/candidate_queue.json').write_text(json.dumps(states,indent=2))
        py=str(root/env/'bin/python')
        try:
            with (root/'logs'/f'{name}_generation.log').open('w') as log:
                result=subprocess.run(['flock','logs/gpu.lock',py,'-u','scripts/run_cloud_candidate.py','--model',name],cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
            states[name]=f'exit_{result.returncode}'
            if result.returncode==0:
                for script in ['summarize_monday_audio.py','check_monday_signal.py']:
                    subprocess.run([py,f'scripts/{script}','--run-dir',f'evaluation/monday/{name}'],cwd=root,check=True)
                subprocess.run(['tar','-czf',str(shared/'results'/f'{name}_cloud.tar.gz'),f'evaluation/monday/{name}',f'logs/{name}_generation.log'],cwd=root,check=True)
                states[name]='completed_and_backed_up'
        except Exception as exc:
            states[name]=f'failed: {type(exc).__name__}: {exc}'
        print(datetime.datetime.now().isoformat(),name,states[name],flush=True)
    (root/'logs/candidate_queue.json').write_text(json.dumps(states,indent=2))
    time.sleep(30)
