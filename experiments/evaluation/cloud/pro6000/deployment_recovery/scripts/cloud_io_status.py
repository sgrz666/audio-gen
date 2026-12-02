from pathlib import Path
import os,json,time
rows=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit(): continue
 try:
  cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if not ('uv sync' in cmd or 'tools/api_server.py' in cmd or 'cloud_prefetch' in cmd) or 'bash -c' in cmd: continue
  io=(p/'io').read_text();fds=[]
  for fd in (p/'fd').iterdir():
   try:
    dest=os.readlink(fd)
    if '/.tmp' in dest or '.incomplete' in dest:
     fds.append({'file':dest,'bytes':fd.stat().st_size})
   except OSError: pass
  rows.append({'pid':p.name,'cmd':cmd[:180],'io':io,'active_files':fds[:5]})
 except OSError: pass
print(json.dumps({'time':time.time(),'processes':rows},indent=2))
