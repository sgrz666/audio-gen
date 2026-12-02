import subprocess,json,time,tarfile,hashlib,datetime,traceback,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'evaluation/cloud/pro6000/adaptation_evaluation';O.mkdir(parents=True,exist_ok=True);ssh=['ssh','-i','C:/Users/dragoncat/.ssh/autodl_hh2_rsa','-p','51616','-o','ConnectTimeout=20','-o','ServerAliveInterval=20','root@gpu-host.example.invalid'];done={};receipt=O/'verified_files.json'
if receipt.exists():done=json.loads(receipt.read_text())
while datetime.datetime.now()<datetime.datetime(2026,11,14,11,40):
 try:
  result=subprocess.run(ssh+['/root/autodl-tmp/hh2/env-ming/bin/python /root/autodl-tmp/hh2/scripts/list_adaptation_outputs.py'],capture_output=True,text=True,encoding='utf8',check=True);manifest=json.loads(result.stdout);byname={r['path']:r for r in manifest['files']};pending=[r['path'] for r in manifest['files'] if done.get(r['path'])!=r['sha256']]
  if pending:
   archive=O/'incoming.tar.gz.part'
   with archive.open('wb') as f:
    proc=subprocess.Popen(ssh+['tar -czf - -C /root/autodl-fs/hh2/results/adaptation_evaluation -T -'],stdin=subprocess.PIPE,stdout=f,stderr=subprocess.PIPE);_,err=proc.communicate(('\n'.join(pending)+'\n').encode(),timeout=3600);assert proc.returncode==0,err.decode(errors='replace')
   with tarfile.open(archive,'r:gz') as tar:
    for member in tar:
     assert member.isfile() and member.name in byname;target=O/member.name;assert target.resolve().is_relative_to(O.resolve());data=tar.extractfile(member).read();expected=byname[member.name]['sha256'];assert hashlib.sha256(data).hexdigest()==expected;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.wav.part');tmp.write_bytes(data);tmp.replace(target);done[member.name]=expected
   receipt.write_text(json.dumps(done,indent=2));archive.unlink()
  grouped={}
  for r in manifest['files']:
   parent=str(Path(r['path']).parent);grouped.setdefault(parent,[]).append(r['record'])
  for parent,rows in grouped.items():
   path=O/parent;path.mkdir(parents=True,exist_ok=True);(path/'attempts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
  for name,value in manifest['configs'].items():
   path=O/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
  (O/'backup_status.json').write_text(json.dumps({'time':datetime.datetime.now().astimezone().isoformat(),'verified_audio':len(done),'remote_audio_snapshot':len(manifest['files'])},indent=2));print('AUDIO_VERIFIED',len(done),flush=True)
 except Exception:print(traceback.format_exc(),flush=True)
 time.sleep(120)
