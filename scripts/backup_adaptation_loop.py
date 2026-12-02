import subprocess,json,time,tarfile,hashlib,datetime,traceback,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'evaluation/cloud/pro6000/experimental_adaptation';O.mkdir(parents=True,exist_ok=True)
ssh=['ssh','-i','C:/Users/dragoncat/.ssh/autodl_hh2_rsa','-p','51616','-o','ConnectTimeout=20','-o','ServerAliveInterval=20','root@gpu-host.example.invalid']
while datetime.datetime.now()<datetime.datetime(2026,11,14,11,35):
 for model in (sys.argv[1:] or ['voxcpm2','ming05']):
  for c in ['0','1','2']:
   name=f'{model}_cluster{c}_verified';receipt=O/(name+'.json')
   if receipt.exists():continue
   remote=f'/root/autodl-fs/hh2/results/experimental_adaptation/{model}/cluster_{c}'
   probe=subprocess.run(ssh+[f'cat {remote}/report.json'],capture_output=True,text=True)
   if probe.returncode:continue
   if json.loads(probe.stdout).get('status')!='completed':continue
   try:
    sealed=subprocess.run(ssh+[f'/root/autodl-tmp/hh2/env-ming/bin/python /root/autodl-tmp/hh2/scripts/seal_adaptation_model.py {model} {c}'],capture_output=True,text=True,check=True);print('SEALED',sealed.stdout,flush=True)
    temp=O/(name+'.tar.gz.part');target=O/(name+'.tar.gz')
    with temp.open('wb') as f:subprocess.run(ssh+[f'tar -czf - -C {remote} -T {remote}/_backup_files.txt'],stdout=f,check=True,timeout=5400)
    with tarfile.open(temp,'r:gz') as tar:
     manifest=json.load(tar.extractfile('_backup_manifest.json'))
     for row in manifest['files']:
      data=tar.extractfile(row['path']).read();assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],row['path']
    temp.replace(target);receipt.write_text(json.dumps({'verified_at':datetime.datetime.now().astimezone().isoformat(),'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'manifest':manifest},indent=2));print('VERIFIED',target,flush=True)
   except Exception:print(traceback.format_exc(),flush=True)
 time.sleep(30)
