"""Preserve original sample rate for codecs that train above16kHz; fixed sample IDs/splits unchanged."""
import json,zipfile,hashlib,tarfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'research/experimental_adaptation_20261113';rows=[json.loads(x) for x in (P/'all_manifest.jsonl').read_text(encoding='utf-8').splitlines()];src={x['sample_id']:x for x in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())};O=R/'audit/experimental_adaptation_native';(O/'audio').mkdir(parents=True,exist_ok=True);records=[]
for archive in sorted({src[x['sample_id']]['archive'] for x in rows}):
 with zipfile.ZipFile(R/archive) as z:
  lookup={}
  for name in z.namelist():
   if name.endswith('/metadata/samples.jsonl'):
    prefix=name.rsplit('/metadata/',1)[0]+'/'
    for x in map(json.loads,z.read(name).decode('utf-8-sig').splitlines()):lookup[x['sample_id']]=prefix+x['audio_path']
  for x in rows:
   m=src[x['sample_id']]
   if m['archive']!=archive:continue
   b=z.read(lookup[x['sample_id']]);assert hashlib.sha256(b).hexdigest()==m['computed_sha256'];p=O/'audio'/(x['sample_id']+'.wav');p.write_bytes(b);records.append({**x,'audio':'/root/autodl-tmp/hh2/data/experimental_adaptation_native/audio/'+p.name,'original_sha256':m['computed_sha256'],'sample_rate':m['sample_rate_hz'],'preprocessing':'Original PCM16 WAV. Resample to model-native rate in its official loader; existing Vox16k encoder input is separately pinned.'})
(O/'manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf-8');a=O.parent/'experimental_adaptation_native.tar.gz'
with tarfile.open(a,'w:gz',compresslevel=1) as t:t.add(O,arcname=O.name)
rec={'bytes':a.stat().st_size,'sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'records':len(records),'archive':str(a)};a.with_suffix('.receipt.json').write_text(json.dumps(rec,indent=2),encoding='utf-8');print(json.dumps(rec))
