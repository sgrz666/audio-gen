"""Create a dated evidence snapshot; retain failed and partial runs, exclude weights."""
import datetime, hashlib, io, json, subprocess, tarfile
from pathlib import Path
root=Path('/root/autodl-tmp/hh2')
shared=Path('/root/autodl-fs/hh2')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
target=shared/'results'/f'evidence_{stamp}.tar.gz'
manifest=[]
paths=[]
for folder in ['evaluation','logs','scripts']:
    paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.lock','.pyc'})
for model in (shared/'models').iterdir():
    paths.extend(p for p in model.glob('hh2_*.json') if p.is_file())
with tarfile.open(target,'w:gz') as archive:
    for path in sorted(set(paths)):
        data=path.read_bytes()
        name=str(path.relative_to(root)) if path.is_relative_to(root) else 'weight_manifests/'+str(path.relative_to(shared/'models'))
        name=name.replace('\\','/')
        info=tarfile.TarInfo(name);info.size=len(data)
        archive.addfile(info,io.BytesIO(data))
        manifest.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    status=subprocess.check_output(['/root/miniconda3/bin/python',str(root/'scripts/cloud_status.py')])
    info=tarfile.TarInfo('snapshot_status.json');info.size=len(status);archive.addfile(info,io.BytesIO(status))
    data=json.dumps({'utc':stamp,'boundary':'Files captured individually; running logs may reflect adjacent instants. Completed status must be checked per run. Weights excluded; pinned source receipts included.','files':manifest},indent=2).encode()
    info=tarfile.TarInfo('backup_manifest.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
h=hashlib.sha256(target.read_bytes()).hexdigest()
target.with_suffix(target.suffix+'.sha256').write_text(h+'  '+target.name+'\n')
print(json.dumps({'archive':str(target),'sha256':h,'files':len(manifest),'bytes':target.stat().st_size}),flush=True)
