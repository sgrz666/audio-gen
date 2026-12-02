import json, pathlib, subprocess, torch, datetime
p=pathlib.Path('/root/autodl-tmp/hh2');p.mkdir(exist_ok=True)
x=torch.ones(4,device='cuda'); torch.cuda.synchronize()
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),'test_sum':x.sum().item(),'file_storage_exists':pathlib.Path('/root/autodl-fs').exists()}
(p/'preflight.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
