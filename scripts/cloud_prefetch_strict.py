"""Pin metadata from official HF, fetch via chosen endpoint, verify LFS hashes."""
import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

p = argparse.ArgumentParser()
p.add_argument('repo')
p.add_argument('--revision', default='main')
p.add_argument('--allow', action='append')
args = p.parse_args()
root = Path('/root/autodl-fs/hh2')
target = root / 'models' / args.repo.replace('/', '__')
target.mkdir(parents=True, exist_ok=True)
manifest = target / 'hh2_source.json'
if manifest.exists():
    source = json.loads(manifest.read_text())
else:
    info = HfApi(endpoint='https://huggingface.co').model_info(args.repo, revision=args.revision, files_metadata=True)
    source = {'repo': args.repo, 'revision': info.sha, 'download_endpoint': 'https://hf-mirror.com', 'files': [{'file': x.rfilename, 'size': x.size, 'sha256': x.lfs.sha256 if x.lfs else None} for x in info.siblings if not args.allow or any(fnmatch.fnmatch(x.rfilename, pattern) for pattern in args.allow)], 'selected_patterns': args.allow}
    manifest.write_text(json.dumps(source, indent=2))
import requests
for item in source['files']:
    if item.get('sha256'):
        continue
    path = target / item['file']
    if path.is_file() and path.stat().st_size == item['size']:
        continue
    url = 'https://huggingface.co/' + args.repo + '/resolve/' + source['revision'] + '/' + item['file']
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    assert len(response.content) == item['size']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    print('PINNED_SMALL_FILE', item['file'], flush=True)
for key in ['http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY']:
    os.environ.pop(key, None)
snapshot_download(args.repo, revision=source['revision'], endpoint='https://hf-mirror.com', local_dir=target,
    allow_patterns=[item['file'] for item in source['files'] if item.get('sha256')], ignore_patterns=['*.mp3','*.wav','*.mp4','*.gguf','*.png','*.jpg'], max_workers=4)
checks = []
for item in source['files']:
    path = target / item['file']
    assert path.is_file(), f'Missing expected file: {path}'
    assert path.stat().st_size == item['size'], f'Size mismatch: {path}'
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    actual = h.hexdigest()
    if item['sha256']:
        assert actual == item['sha256'], f'Hash mismatch: {path}'
    checks.append({'file':item['file'], 'bytes':path.stat().st_size, 'sha256':actual, 'official_lfs_match': bool(item['sha256'])})
(target / 'hh2_verified.json').write_text(json.dumps(checks, indent=2))
print(f'VERIFIED {args.repo} {source["revision"]}', flush=True)
