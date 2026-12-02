"""Verify final evidence and finish CPU screening after cloud can be released."""
import hashlib,json,subprocess,sys,tarfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R/'evaluation/cloud/pro6000';P=B/'evaluation/ming_diagnostic_20261113';A=B/'snapshots/ming_diagnostic_final.tar.gz'
receipt=json.loads(A.with_suffix('.receipt.json').read_text(encoding='utf-8'))
assert hashlib.sha256(A.read_bytes()).hexdigest()==receipt['sha256']
with tarfile.open(A) as tar:
    manifest=json.load(tar.extractfile('manifest.json'));hashes={x['path']:x for x in manifest};verified=0
    for m in tar:
        if m.name not in hashes:continue
        assert m.isfile();data=tar.extractfile(m).read();assert len(data)==hashes[m.name]['bytes'] and hashlib.sha256(data).hexdigest()==hashes[m.name]['sha256'];verified+=1
        target=(B/m.name).resolve();assert target.is_relative_to(B.resolve());target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:
            backup=target.with_name(target.name+'.interrupted_copy')
            assert not backup.exists(),'Inspect previous interrupted copy first'
            target.replace(backup)
            target.write_bytes(data)
        elif not target.exists():target.write_bytes(data)
assert verified==len(manifest)
(P/'final_backup_verified.json').write_text(json.dumps({'archive':str(A),'sha256':receipt['sha256'],'verified_files':verified},indent=2),encoding='utf-8')
print(json.dumps({'phase':'BACKUP_VERIFIED_GPU_CAN_RELEASE','files':verified}),flush=True)
for cond in ['clone_raw','clone_split','clone_no_spk','builtin_raw']:
    d=P/cond;trans=d/'asr_transcripts.jsonl';n=len(trans.read_text(encoding='utf-8').splitlines()) if trans.exists() else 0
    expected=len((d/'attempts.jsonl').read_text(encoding='utf-8').splitlines())
    with (d/'asr_cpu_finish.log').open('w',encoding='utf-8') as log:
        if n<expected:
            subprocess.run([sys.executable,str(R/'scripts/transcribe_expanded_audio.py'),'--model-dir',str(R/'models/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'),'--run-dir',str(d.relative_to(R))],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,str(R/'scripts/build_asr_screening.py'),'--run-dir',str(d.relative_to(R))],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(json.dumps({'phase':'CPU_SCREENED','condition':cond}),flush=True)
subprocess.run([sys.executable,str(R/'scripts/summarize_ming_diagnostic.py')],check=True)
