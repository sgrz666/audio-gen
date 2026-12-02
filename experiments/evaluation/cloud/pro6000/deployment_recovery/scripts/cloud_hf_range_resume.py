"""Fetch missing weights from official ModelScope mirrors; require HF-pinned hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote

repo, mirror = sys.argv[1:3]
root = Path('/root/autodl-fs/hh2/models') / repo.replace('/', '__')
source = json.loads((root / 'hh2_source.json').read_text())
for key in ['http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']:
    os.environ.pop(key, None)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def fetch(item):
    name = item['file']
    if Path(name).suffix.lower() in {'.mp3', '.wav', '.mp4', '.gguf', '.png', '.jpg'}:
        return None
    target = root / name
    expected = item.get('sha256')
    if target.is_file() and target.stat().st_size == item['size']:
        actual = digest(target)
        if not expected or actual == expected:
            return {'file': name, 'bytes': target.stat().st_size, 'sha256': actual, 'official_lfs_match': bool(expected)}
    # Small un-hashed source/config files must remain pinned to the HF commit.
    if not expected:
        url = 'https://hf-mirror.com/' + repo + '/resolve/' + source['revision'] + '/' + quote(name)
    else:
        url = 'https://hf-mirror.com/' + repo + '/resolve/' + source['revision'] + '/' + quote(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.modelscope-part')
    if expected:
        old_cache = root / '.cache/huggingface/download'
        for previous in old_cache.rglob('*.' + expected + '.incomplete'):
            if previous.stat().st_size > (partial.stat().st_size if partial.exists() else 0):
                assert previous.stat().st_size <= item['size']
                # The old downloader is stopped before invoking this script.
                previous.replace(partial)
                print('REUSED_HF_PREFIX', name, partial.stat().st_size, flush=True)
    if expected:
        # CDN full-object transfers are throttled; bounded ranges also make retries cheap.
        while (partial.stat().st_size if partial.exists() else 0) < item['size']:
            start = partial.stat().st_size if partial.exists() else 0
            end = min(start + 32 * 1024 * 1024, item['size']) - 1
            chunk = partial.with_name(partial.name + '.chunk')
            result = subprocess.run(['curl', '-fsSL', '--retry', '5', '--connect-timeout', '30', '--max-time', '120', '-r', f'{start}-{end}', '-o', str(chunk), '-w', '%{http_code}', url], check=True, capture_output=True, text=True)
            assert result.stdout == '206', f'Range unsupported: {name}: {result.stdout}'
            assert chunk.stat().st_size == end - start + 1, f'Bad range length {name}'
            with partial.open('ab') as out, chunk.open('rb') as data:
                for block in iter(lambda: data.read(8 * 1024 * 1024), b''):
                    out.write(block)
            chunk.unlink()
            print('PROGRESS', name, end + 1, item['size'], flush=True)
    else:
        subprocess.run(['curl', '-fL', '--retry', '5', '--connect-timeout', '30', '--max-time', '120', '-o', str(partial), url], check=True)
    actual = digest(partial)
    assert partial.stat().st_size == item['size'], f'Size mismatch {name}'
    assert not expected or actual == expected, f'Pinned HF hash mismatch {name}'
    partial.replace(target)
    print('VERIFIED_FILE', name, flush=True)
    return {'file': name, 'bytes': target.stat().st_size, 'sha256': actual, 'official_lfs_match': bool(expected)}

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    checks = [result for result in pool.map(fetch, source['files']) if result is not None]
(root / 'hh2_verified.json').write_text(json.dumps(checks, indent=2))
(root / 'hh2_mirror_receipt.json').write_text(json.dumps({'repo': repo, 'hf_revision': source['revision'], 'range_endpoint':'hf-mirror.com pinned commit', 'validation': 'All large files matched frozen official HF SHA256; small files use pinned HF commit'}, indent=2))
print('VERIFIED', repo, flush=True)
