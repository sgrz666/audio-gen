import hashlib,json,sys
from pathlib import Path
model,c=sys.argv[1:3];assert model in ['voxcpm2','ming05','qwen17','audio8','moss4'];assert c in ['0','1','2']
O=Path('/root/autodl-fs/hh2/results/experimental_adaptation')/model/('cluster_'+c)
report=json.loads((O/'report.json').read_text());assert report['status']=='completed'
paths=[p for p in O.iterdir() if p.is_file() and p.suffix in ['.json','.jsonl','.yaml'] and not p.name.startswith('_backup')]
if model=='voxcpm2':
 selected=Path(report['selected_checkpoint']);last=O/'checkpoints'/f"step_{report['planned_optimizer_steps']:07d}";paths+=list(selected.rglob('*'))+list(last.rglob('*'))
elif model=='ming05':
 paths.append(O/'best.pt');latest=O/'checkpoints'/(O/'checkpoints/latest.txt').read_text().strip()
 def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 if digest(latest)!=digest(O/'best.pt'):paths+=[latest,O/'checkpoints/latest.txt']
elif model=='qwen17':
 paths += [p for p in (O/'best').rglob('*') if p.is_file() and not p.is_symlink()]
elif model=='audio8':
 paths += [p for p in (O/'model').iterdir() if p.is_file() and not p.is_symlink()]
elif model=='moss4':
 paths += [O/'best.safetensors',O/'latest.safetensors']
paths=sorted(set(p for p in paths if p.is_file()));manifest={'model':model,'cluster':c,'files':[{'path':p.relative_to(O).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
(O/'_backup_manifest.json').write_text(json.dumps(manifest,indent=2));(O/'_backup_files.txt').write_text('\n'.join([x['path'] for x in manifest['files']]+['_backup_manifest.json'])+'\n');print(json.dumps({'root':str(O),'files':len(paths),'bytes':sum(x['bytes'] for x in manifest['files'])}))
