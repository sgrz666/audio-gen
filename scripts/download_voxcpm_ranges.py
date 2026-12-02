"""Resumable verified byte-range download of pinned official model files."""
import concurrent.futures,hashlib,json,time,argparse
from pathlib import Path
import requests
from huggingface_hub import HfApi
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--source',default='evaluation/monday/model_source.json');parser.add_argument('--output',default='models/VoxCPM2');parser.add_argument('--receipt',default='evaluation/monday/weight_verification.json');parser.add_argument('--files',nargs='+',default=['model.safetensors','audiovae.pth']);args=parser.parse_args()
source=json.loads((R/args.source).read_text())
info=HfApi().model_info(source['repo'],revision=source['revision'],files_metadata=True)
out=R/args.output;out.mkdir(parents=True,exist_ok=True);chunks=out/'.range_parts';chunks.mkdir(exist_ok=True)
receipt=[]
for item in info.siblings:
    if item.rfilename not in args.files:continue
    size=item.size;expected=item.lfs.sha256;dest=out/item.rfilename
    assert dest.resolve().is_relative_to(out.resolve())
    dest.parent.mkdir(parents=True,exist_ok=True)
    (chunks/item.rfilename).parent.mkdir(parents=True,exist_ok=True)
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
        return h.hexdigest()
    if dest.exists() and dest.stat().st_size==size and digest(dest)==expected:
        receipt.append({'file':item.rfilename,'bytes':size,'sha256':expected,'verified':True});continue
    step=8*1024*1024;starts=list(range(0,size,step))
    def fetch(start):
        end=min(size-1,start+step-1);part=chunks/(item.rfilename+'.'+str(start));length=end-start+1
        if part.exists() and part.stat().st_size==length:return length
        url=f'https://huggingface.co/{source["repo"]}/resolve/{source["revision"]}/{item.rfilename}?part={start}'
        for attempt in range(4):
            try:
                r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(20,60))
                assert r.status_code==206,(r.status_code,start)
                assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{size}'
                assert len(r.content)==length
                tmp=part.with_suffix(part.suffix+'.tmp');tmp.write_bytes(r.content);tmp.replace(part);return length
            except Exception:
                if attempt==3:raise
                time.sleep(1+attempt)
    completed=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(fetch,s) for s in starts]
        for f in concurrent.futures.as_completed(futures):
            completed+=f.result()
            print(f'{item.rfilename}: {completed}/{size} bytes',flush=True)
    tmp=out/(item.rfilename+'.assembling')
    with tmp.open('wb') as f:
        for start in starts:f.write((chunks/(item.rfilename+'.'+str(start))).read_bytes())
    assert tmp.stat().st_size==size and digest(tmp)==expected,'Full-file checksum mismatch'
    tmp.replace(dest);receipt.append({'file':item.rfilename,'bytes':size,'sha256':expected,'verified':True})
    (R/args.receipt).write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print('VERIFIED '+item.rfilename,flush=True)
