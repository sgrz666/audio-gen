"""Resident official Fish server, localhost-only, frozen texts and per-request seeds."""
import hashlib,json,os,signal,subprocess,time,traceback
from pathlib import Path
import msgpack,requests,soundfile as sf
root=Path('/root/autodl-tmp/hh2');code=root/'external/fish-speech';out=root/'evaluation/monday/fish_drama3_reference';out.mkdir(exist_ok=True)
py=root/'env-fish/bin/python';weights=Path('/root/autodl-fs/hh2/models/fishaudio__drama-3')
assert (weights/'hh2_verified.json').exists()
url='http://127.0.0.1:18733'
session=requests.Session();session.trust_env=False
cases_path=root/'evaluation/monday/cases.jsonl';protocol=json.loads((root/'evaluation/monday/protocol.json').read_text())
assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==protocol['case_sha256']
log=(root/'logs/fish_reference_server.log').open('w')
cmd=[str(py),'-u','tools/api_server.py','--listen','127.0.0.1:18733','--llama-checkpoint-path',str(weights),'--device','cuda:0']
server=subprocess.Popen(cmd,cwd=code,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
    deadline=time.monotonic()+900
    while True:
        if server.poll() is not None: raise RuntimeError(f'Server exited {server.returncode}; inspect server log')
        try:
            response=session.get(url+'/v1/health',timeout=3)
            if response.ok: break
        except requests.RequestException: pass
        if time.monotonic()>deadline: raise TimeoutError('Server not ready in 15 minutes')
        time.sleep(3)
    defaults=session.get(url+'/v1/tts/defaults',timeout=10);defaults.raise_for_status()
    refsdir=Path('/root/autodl-fs/hh2/references')
    refs=json.loads((refsdir/'cloud_reference_manifest.json').read_text())
    for idx,ref in enumerate(refs,1):
        refpath=refsdir/ref['audio'];assert hashlib.sha256(refpath.read_bytes()).hexdigest()==ref['sha256']
        out=root/'evaluation/monday'/f'fish_drama3_ref_{idx}';out.mkdir(exist_ok=True)
        reference_id='hh2-frozen-'+ref['sha256'][:12]
        with refpath.open('rb') as audio_file:
            registration=session.post(url+'/v1/references/add',data={'id':reference_id,'text':'<|speaker:0|>'+ref['text']},files={'audio':(refpath.name,audio_file,'audio/wav')},timeout=60)
        registration.raise_for_status()
        (out/'reference_registration.json').write_text(registration.text)
        config={'source':json.loads((weights/'hh2_source.json').read_text()),'code_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=code,text=True).strip(),'defaults':defaults.json(),'seeds':protocol['seeds'],'reference':ref,'reference_id':reference_id,'speaker_control':'speaker:0 prefix on reference and target','condition':'fixed development reference; identity/transcript unverified; single_chunk; native FP8 experts; official server','timing_boundary':'HTTP request to complete response; model remains loaded; nonstreaming; first request cold','runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (out/'config.json').write_text(json.dumps(config,indent=2))
        records=out/'attempts.jsonl'
        done={(r['case_id'],r['seed']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
        for case in map(json.loads,cases_path.read_text().splitlines()):
            for seed in protocol['seeds']:
                if (case['case_id'],seed) in done:continue
                row={k:case[k] for k in ['case_id','text','category']};row.update(seed=seed,audio=f'{case["case_id"]}_seed{seed}.wav',quality_review_status='pending')
                start=time.perf_counter()
                try:
                    payload={'reference_id':reference_id,'text':'<|speaker:0|>'+case['text'],'format':'wav','streaming':False,'seed':seed,'single_chunk':True,'max_new_tokens':1024}
                    response=session.post(url+'/v1/tts',data=msgpack.packb(payload,use_bin_type=True),headers={'Content-Type':'application/msgpack'},timeout=180)
                    response.raise_for_status();elapsed=time.perf_counter()-start
                    (out/row['audio']).write_bytes(response.content)
                    audio,sr=sf.read(out/row['audio'])
                    import numpy as np
                    assert audio.size and np.isfinite(audio).all()
                    row.update(runtime_status='generated',generation_seconds=elapsed,duration_s=len(audio)/sr,sample_rate=sr,peak_absolute=float(np.abs(audio).max()),audio_sha256=hashlib.sha256(response.content).hexdigest())
                except Exception:row.update(runtime_status='failed',elapsed_seconds=time.perf_counter()-start,error=traceback.format_exc())
                with records.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                print(json.dumps(row),flush=True)
                if row['runtime_status']=='failed':raise RuntimeError('Stopped after first request failure')
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
    log.close()
