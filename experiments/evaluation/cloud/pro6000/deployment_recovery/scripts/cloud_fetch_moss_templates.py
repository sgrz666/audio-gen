import json,hashlib,requests
from pathlib import Path
for repo in ['OpenMOSS-Team/MOSS-TTS-v1.5','OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5']:
 root=Path('/root/autodl-fs/hh2/models')/repo.replace('/','__');source=json.loads((root/'hh2_source.json').read_text())
 url='https://huggingface.co/api/models/'+repo+'/revision/'+source['revision']
 response=requests.get(url,timeout=40);response.raise_for_status();files=[x['rfilename'] for x in response.json()['siblings'] if x['rfilename'].endswith('.jinja')]
 assert files,repo
 receipt=[]
 for name in files:
  response=requests.get('https://huggingface.co/'+repo+'/resolve/'+source['revision']+'/'+name,timeout=60);response.raise_for_status()
  path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(response.content)
  receipt.append({'file':name,'sha256':hashlib.sha256(response.content).hexdigest(),'pinned_revision':source['revision']})
 (root/'hh2_template_receipt.json').write_text(json.dumps(receipt,indent=2));print(repo,receipt,flush=True)
