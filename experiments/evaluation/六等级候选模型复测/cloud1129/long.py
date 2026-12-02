import json,time,hashlib
from pathlib import Path
import requests,msgpack,soundfile as sf,io
base=Path('/root/autodl-tmp/hh2/cloud1129')
out=base/'drama_long';out.mkdir(exist_ok=True)
refs={r['role']:r for r in json.loads((base/'cloud_reference_manifest.json').read_text())}
cases=[json.loads(x) for x in (base/'cases.jsonl').read_text().splitlines()]
session=requests.Session();session.trust_env=False
for role,ref in refs.items():
 choices=sorted((c for c in cases if c['category']==role),key=lambda c:-len(c['text']))[:2]
 registration=base/'drama'/role/'reference_registration.json'
 for tick in range(600):
  if registration.exists():break
  time.sleep(2)
 else:raise TimeoutError(role)
 for c in choices:
  for seed in (29,43):
   payload=dict(reference_id='hh2-nov29-'+ref['sha256'][:12],text='<|speaker:0|>'+c['text'],format='wav',streaming=False,seed=seed,single_chunk=True,max_new_tokens=1024)
   r=session.post('http://127.0.0.1:18733/v1/tts',data=msgpack.packb(payload,use_bin_type=True),headers={'Content-Type':'application/msgpack'},timeout=180);r.raise_for_status()
   wave=out/(c['case_id']+f'_seed{seed}.wav');wave.write_bytes(r.content);info=sf.info(io.BytesIO(r.content))
   with (out/'records.jsonl').open('a') as f:f.write(json.dumps(dict(case=c['case_id'],seed=seed,seconds=info.duration,sha256=hashlib.sha256(r.content).hexdigest()))+'\n')
