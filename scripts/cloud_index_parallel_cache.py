from pathlib import Path
import os,shutil,concurrent.futures,subprocess,time
src=Path('/root/autodl-fs/hh2/uv-cache-index');dst=Path('/root/autodl-tmp/hh2/uv-cache-index-local')
if Path('/proc/25561/cmdline').exists():
 assert b'cp' in Path('/proc/25561/cmdline').read_bytes()
 os.kill(25561,15)
 time.sleep(2)
def copy(p):
 target=dst/p.relative_to(src)
 if p.is_symlink():
  if not target.exists() and not target.is_symlink(): target.symlink_to(os.readlink(p))
 elif not target.exists() or target.stat().st_size!=p.stat().st_size:
  shutil.copy2(p,target)
count=0
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
 futures=[]
 for parent,dirs,files in os.walk(src,followlinks=False):
  base=Path(parent);(dst/base.relative_to(src)).mkdir(parents=True,exist_ok=True)
  for name in list(dirs):
   path=base/name
   if path.is_symlink(): copy(path);dirs.remove(name)
  for name in files: futures.append(pool.submit(copy,base/name))
 for future in concurrent.futures.as_completed(futures):
  future.result();count+=1
print('CACHE_COPY_COMPLETE',count,flush=True)
os.execv('/bin/bash',['bash','/root/autodl-tmp/hh2/scripts/cloud_index_prepare_localcache.sh'])
