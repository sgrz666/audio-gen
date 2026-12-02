from pathlib import Path
import os,time,hashlib,json
root=Path('/root/autodl-tmp/hh2');p=Path('/proc/26447/cmdline')
if p.exists():
 assert b'uv sync --locked --no-dev --python 3.11' in p.read_bytes().replace(bytes([0]),b' ')
 os.kill(26447,15);time.sleep(2)
lock=root/'external/index-tts/uv.lock';raw=lock.read_bytes();backup=root/'logs/index_uv_original.lock'
assert not backup.exists();backup.write_bytes(raw)
s=raw.decode();count=s.count('https://files.pythonhosted.org/packages/');assert count>0
s=s.replace('https://files.pythonhosted.org/packages/','https://mirrors.aliyun.com/pypi/packages/')
lock.write_text(s)
(root/'logs/index_mirror_change.json').write_text(json.dumps({'changed_urls':count,'versions_and_hashes':'unchanged','original_sha256':hashlib.sha256(raw).hexdigest(),'mirror_lock_sha256':hashlib.sha256(lock.read_bytes()).hexdigest()},indent=2))
os.execv('/bin/bash',['bash',str(root/'scripts/cloud_index_prepare_localcache.sh')])
