import hashlib,io,json,tarfile,subprocess
from pathlib import Path
P=Path('/root/autodl-fs/hh2/results/voxcpm_training_preflight');R=Path('/root/autodl-tmp/hh2')
for phase in ['initial','resume','inference']:assert json.loads((P/(phase+'_report.json')).read_text())['status']=='completed'
(P/'environment_freeze.txt').write_bytes(subprocess.check_output([str(R/'env-vox/bin/pip'),'freeze']))
files=[]
for p in P.rglob('*'):
    if not p.is_file():continue
    rel=p.relative_to(P)
    if rel.parts[0]=='checkpoints' and len(rel.parts)>2 and rel.parts[1] not in ['latest','step_0000019']:continue
    files.append((p,'training_preflight/'+rel.as_posix()))
for name in ['voxcpm_training_preflight.py','voxcpm_preflight_inference.py','train_voxcpm_finetune_v203.py']:
    files.append((R/'scripts'/name,'training_preflight/source/'+name))
for name in ['vox_training_initial.log','vox_training_initial_retry1.log','vox_training_resume.log','vox_tensorboardx_install.log','vox_preflight_inference.log']:
    files.append((R/'logs'/name,'training_preflight/run_logs/'+name))
out=P.parent/'voxcpm_training_preflight_final.tar.gz';manifest=[]
with tarfile.open(out,'w:gz') as tar:
    for p,name in files:
        data=p.read_bytes();item=tarfile.TarInfo(name);item.size=len(data);tar.addfile(item,io.BytesIO(data));manifest.append({'path':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
    data=json.dumps(manifest).encode();item=tarfile.TarInfo('manifest.json');item.size=len(data);tar.addfile(item,io.BytesIO(data))
receipt={'archive':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'files':len(files),'bytes':out.stat().st_size,'scope':'Engineering test only. Retains final full checkpoint and initial-step19 full checkpoint; other redundant intermediate checkpoints excluded.'}
out.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
