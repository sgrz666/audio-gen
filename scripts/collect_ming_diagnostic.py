"""Collect each finished GPU condition once; verify audio then screen on CPU."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/cloud/pro6000/evaluation/ming_diagnostic_20261113';P.mkdir(parents=True,exist_ok=True)
host='root@gpu-host.example.invalid';key='C:/Users/dragoncat/.ssh/autodl_hh2_rsa'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-i',key,'-p','51616',host]
scp=['scp','-o','BatchMode=yes','-o','ConnectTimeout=10','-i',key,'-P','51616']
remote='/root/autodl-tmp/hh2/evaluation/ming_diagnostic_20261113'
conds=['clone_raw','clone_split','clone_no_spk','builtin_raw'];done={};deadline=time.monotonic()+6500
while len(done)<4 and time.monotonic()<deadline:
    code="import pathlib,json; p=pathlib.Path('"+remote+"'); print(json.dumps({d.name:[json.loads(x).get('runtime_status') for x in (d/'attempts.jsonl').read_text().splitlines()] for d in p.iterdir() if d.is_dir() and (d/'attempts.jsonl').exists()}))"
    import shlex
    status=json.loads(subprocess.check_output(ssh+['/root/miniconda3/bin/python -c '+shlex.quote(code)],text=True,timeout=30))
    print(json.dumps({'phase':'collecting','counts':{k:len(v) for k,v in status.items()},'downloaded':list(done)}),flush=True)
    for cond in conds:
        if cond in done or cond not in status:continue
        if len(status[cond])<33 and 'failed' not in status[cond]:continue
        subprocess.run(scp+['-r',host+':'+remote+'/'+cond,str(P)],check=True,timeout=600)
        d=P/cond;records=[json.loads(x) for x in (d/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
        for x in records:
            if x['runtime_status']!='generated':continue
            for fn,sha in [('audio','audio_sha256'),('float_audio','float_sha256')]:assert hashlib.sha256((d/x[fn]).read_bytes()).hexdigest()==x[sha]
        with (d/'asr_cpu.log').open('w',encoding='utf-8') as log:
            cmd=[sys.executable,str(R/'scripts/transcribe_expanded_audio.py'),'--model-dir',str(R/'models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'),'--run-dir',str(d.relative_to(R))]
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,str(R/'scripts/build_asr_screening.py'),'--run-dir',str(d.relative_to(R))],stdout=log,stderr=subprocess.STDOUT,check=True)
        done[cond]={'verified_attempts':len(records),'verified_audio_files':2*sum(x['runtime_status']=='generated' for x in records),'local_asr_complete':True}
        (P/'collection_status.json').write_text(json.dumps(done,indent=2),encoding='utf-8')
    if len(done)<4:time.sleep(45)
if len(done)!=4:raise TimeoutError('Incomplete diagnostic; see status')
for name in ['protocol.json','completed.json']:
    subprocess.run(scp+[host+':'+remote+'/'+name,str(P/name)],check=True,timeout=60)
print(json.dumps({'phase':'complete','conditions':done}),flush=True)
