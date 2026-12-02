from pathlib import Path
import shutil,hashlib,json
root=Path('/root/autodl-tmp/hh2')
src=root/'external/FireRedTTS3'; dst=root/'external/FireRedTTS3-sdpa'
assert not dst.exists(), 'Preserve existing compatibility copy'
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','__pycache__'))
records=[]
for rel in ['fireredtts3/llm/fireredtts3_base.py','fireredtts3/redae/redae.py']:
 p=dst/rel; raw=p.read_bytes(); s=raw.decode(); count=s.count('flash_attention_2'); assert count>0
 p.write_text(s.replace('flash_attention_2','sdpa'))
 records.append({'file':rel,'replacements':count,'original_sha256':hashlib.sha256(raw).hexdigest(),'sdpa_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(root/'logs/firered_sdpa_adapter.json').write_text(json.dumps(records,indent=2))
print(records)
