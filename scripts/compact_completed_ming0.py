import json,torch,hashlib
from pathlib import Path
O=Path('/root/autodl-fs/hh2/results/experimental_adaptation/ming05/cluster_0');assert json.loads((O/'report.json').read_text())['status']=='completed';assert not (O/'_backup_manifest.json').exists(),'backup already sealed; do not mutate'
latest=O/'checkpoints'/(O/'checkpoints/latest.txt').read_text().strip();old=O/'best.pt';saved=torch.load(old,map_location='cpu',weights_only=False);compact={k:saved[k] for k in ['format_version','trainable','config','progress']};tmp=O/'best.pt.compact';torch.save(compact,tmp);check=torch.load(tmp,map_location='cpu',weights_only=False);assert all(torch.equal(v,check['trainable'][k]) for k,v in saved['trainable'].items());tmp.replace(old)
removed=[]
for path in (O/'checkpoints').glob('step_*.pt'):
 if path!=latest:
  assert path.resolve().is_relative_to(O.resolve());removed.append({'path':str(path),'bytes':path.stat().st_size});path.unlink()
(O/'retention_receipt.json').write_text(json.dumps({'policy':'Selected exact trainable tensors retained in compact best.pt; final full optimizer checkpoint retained. Unselected intermediate checkpoint discarded. No inference parameter changed.','selected_step':saved['progress']['step'],'removed':removed},indent=2));print(json.dumps({'retained_best':old.stat().st_size,'retained_latest':latest.stat().st_size,'removed':removed}))
