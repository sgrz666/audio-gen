"""Small temporary write/read probe to identify deployment I/O bottlenecks."""
import json,os,time
from pathlib import Path
for directory in ['/root/autodl-tmp/hh2/logs','/root/autodl-fs/hh2/results']:
    p=Path(directory)/'hh2_io_probe.tmp'
    assert not p.exists()
    data=os.urandom(1024*1024);t=time.perf_counter()
    with p.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    write=time.perf_counter()-t;t=time.perf_counter()
    assert p.read_bytes()==data
    read=time.perf_counter()-t;p.unlink()
    print(json.dumps({'directory':directory,'bytes':len(data),'write_seconds':write,'read_seconds':read}),flush=True)
