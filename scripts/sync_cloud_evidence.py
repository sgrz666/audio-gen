"""Local-only evidence puller for this finite cloud run; never uses local GPU."""
import argparse, datetime, hashlib, json, subprocess, tarfile, time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
dest=root/'evaluation/cloud/pro6000/snapshots';dest.mkdir(parents=True,exist_ok=True)
key='C:/Users/dragoncat/.ssh/autodl_hh2_rsa'
host='root@gpu-host.example.invalid'
def verify(path,expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, 'Archive SHA256 mismatch'
    with tarfile.open(path) as archive:
        manifest=json.load(archive.extractfile('backup_manifest.json'))
        for item in manifest['files']:
            data=archive.extractfile(item['path']).read()
            assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item['path']
        status=json.load(archive.extractfile('snapshot_status.json'))
    receipt={'verified_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'archive':path.name,'sha256':expected,'verified_files':len(manifest['files']),'status':status}
    path.with_suffix('.verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    (dest/'latest_verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt
def sync():
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',key,'-p','51616',host,'/root/miniconda3/bin/python /root/autodl-tmp/hh2/scripts/cloud_backup_snapshot.py'],capture_output=True,text=True,timeout=240,check=True)
    remote=json.loads(result.stdout.strip().splitlines()[-1])
    path=dest/Path(remote['archive']).name
    partial=path.with_suffix(path.suffix+'.partial')
    subprocess.run(['scp','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',key,'-P','51616',host+':'+remote['archive'],str(partial)],check=True,timeout=1800)
    receipt=verify(partial,remote['sha256'])
    partial.replace(path)
    receipt['archive']=path.name
    path.with_suffix('.verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    (dest/'latest_verified.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify');p.add_argument('--watch',action='store_true');args=p.parse_args()
    if args.verify:
        path=Path(args.verify);print(json.dumps(verify(path,path.with_suffix(path.suffix+'.sha256').read_text().split()[0])))
    elif args.watch:
        deadline=datetime.datetime.fromisoformat('2026-11-14T11:20:00+08:00')
        while datetime.datetime.now(datetime.timezone.utc)<deadline:
            time.sleep(600)
            try: result=sync()
            except Exception as exc: result={'error':str(exc),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
            with (dest/'sync_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result)+'\n')
    else: print(json.dumps(sync()))
