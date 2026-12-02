"""Capture reproducibility metadata only; no credentials, caches, or weights."""
import json,subprocess,hashlib,tarfile,datetime
from pathlib import Path
r=Path('/root/autodl-tmp/hh2');o=r/'evaluation/rtx6000_deployment_record';o.mkdir(exist_ok=True)
def capture(name,cmd):
 p=subprocess.run(cmd,text=True,capture_output=True,timeout=90);(o/name).write_text(p.stdout+'\nSTDERR\n'+p.stderr);return p.returncode
capture('gpu.txt',['nvidia-smi']);capture('os.txt',['uname','-a']);capture('disk.txt',['df','-h',str(r),'/root/autodl-fs']);capture('system_packages.txt',['/root/miniconda3/bin/python','-m','pip','freeze'])
envs=[]
for d in sorted(r.glob('env*')):
 p=d/'bin/python'
 if p.exists():envs.append({'environment':str(d),'freeze_exit':capture(d.name+'_freeze.txt',[str(p),'-m','pip','freeze'])})
(o/'environments.json').write_text(json.dumps(envs,indent=2))
models=[]
for source in Path('/root/autodl-fs/hh2/models').glob('*/hh2_source.json'):
 x={'directory':source.parent.name,'source':json.loads(source.read_text())};v=source.parent/'hh2_verified.json'
 if v.exists():x['verification']=json.loads(v.read_text())
 models.append(x)
(o/'model_sources_and_verification.json').write_text(json.dumps(models,ensure_ascii=False,indent=2))
(o/'scope.json').write_text(json.dumps({'captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'purpose':'Rebuild metadata; excludes weights and environment binaries. Rebuild is not yet tested from clean machine.','models':len(models),'environments':len(envs)},indent=2))
target=Path('/root/autodl-fs/hh2/results/rtx6000_deployment_record.tar.gz')
with tarfile.open(target,'w:gz') as t:
 t.add(o,arcname='rtx6000_deployment_record')
 for p in (r/'scripts').glob('*'):
  if p.is_file() and p.suffix in ['.py','.sh','.yaml','.json']:t.add(p,arcname='scripts/'+p.name)
receipt={'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'archive':str(target)}
target.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
