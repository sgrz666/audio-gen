from pathlib import Path
import json
weights=Path('/root/autodl-fs/hh2/models/Zyphra__ZONOS3-Mini')
assert (weights/'hh2_verified.json').exists()
source=json.loads((weights/'hh2_source.json').read_text());base=Path('/root/autodl-fs/hh2/hf-zonos-cache/hub/models--Zyphra--ZONOS3-Mini');snapshot=base/'snapshots'/source['revision']
for item in source['files']:
 target=weights/item['file'];assert target.is_file()
 link=snapshot/item['file'];link.parent.mkdir(parents=True,exist_ok=True)
 if not link.exists(): link.symlink_to(target)
(base/'refs').mkdir(parents=True,exist_ok=True);(base/'refs/main').write_text(source['revision'])
print('PINNED_OFFLINE_CACHE',source['revision'])
