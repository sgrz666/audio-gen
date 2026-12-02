import requests,json,hashlib
from pathlib import Path
for name,rev in [('MOSS-TTS-v1.5','cdd3b911b1585e3f2dbc7775ef10f9926f58850a'),('MOSS-TTS-Local-Transformer-v1.5','be7766a6735b98bd793f7c79fb720b4d0f5d13b8')]:
 url=f'https://huggingface.co/OpenMOSS-Team/{name}/resolve/{rev}/chat_template.jinja'
 r=requests.get(url,timeout=30);r.raise_for_status()
 p=Path('research/model_templates')/name;p.mkdir(parents=True,exist_ok=True);(p/'chat_template.jinja').write_bytes(r.content)
 receipt=[{'file':'chat_template.jinja','sha256':hashlib.sha256(r.content).hexdigest(),'pinned_revision':rev,'source':url}]
 (p/'hh2_template_receipt.json').write_text(json.dumps(receipt,indent=2));print(name,len(r.content),flush=True)
