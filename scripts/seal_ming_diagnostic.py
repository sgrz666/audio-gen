"""Finite final GPU evidence archive; excludes weights and never shuts down."""
import hashlib,io,json,tarfile,time
from pathlib import Path
R=Path('/root/autodl-tmp/hh2');P=R/'evaluation/ming_diagnostic_20261113'
deadline=time.monotonic()+6000
while not (P/'completed.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('GPU completion marker missing')
    time.sleep(15)
files=[p for p in P.rglob('*') if p.is_file()]+[R/'scripts/run_ming_diagnostic.py',R/'logs/ming_diagnostic.log']
out=Path('/root/autodl-fs/hh2/results/ming_diagnostic_final.tar.gz');manifest=[]
with tarfile.open(out,'w:gz') as tar:
    for p in files:
        data=p.read_bytes();name=p.relative_to(R).as_posix();item=tarfile.TarInfo(name);item.size=len(data);tar.addfile(item,io.BytesIO(data));manifest.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    data=json.dumps(manifest).encode();item=tarfile.TarInfo('manifest.json');item.size=len(data);tar.addfile(item,io.BytesIO(data))
receipt={'archive':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'files':len(manifest),'bytes':out.stat().st_size}
out.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
