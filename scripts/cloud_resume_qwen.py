"""Wait for resumed uploads, verify, and run the cloud diagnostic."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

root = Path('/root/autodl-tmp/hh2')
model = root / 'models/Qwen3-TTS-12Hz-1.7B-CustomVoice'
receipts = json.loads((root / 'evaluation/monday/qwen17/weight_verification.json').read_text())
deadline = time.monotonic() + 7200
for item in receipts:
    dest = model / item['file']
    upload = Path(str(dest) + '.upload')
    while not (upload.exists() and upload.stat().st_size == item['bytes']):
        if time.monotonic() > deadline:
            raise TimeoutError(f'Upload timeout: {item["file"]}')
        print(f'Waiting for upload: {item["file"]}', flush=True)
        time.sleep(30)
    h = hashlib.sha256()
    with upload.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    assert h.hexdigest() == item['sha256'], f'Checksum mismatch: {upload}'
    upload.replace(dest)
    print(f'Verified: {item["file"]}', flush=True)
python = str(root / 'env-qwen/bin/python')
with (root / 'logs/qwen_generation.log').open('w') as log:
    subprocess.run(['flock', 'logs/gpu.lock', python, '-u', 'scripts/run_monday_qwen.py'], cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
for script in ['summarize_monday_audio.py', 'check_monday_signal.py']:
    subprocess.run([python, f'scripts/{script}', '--run-dir', 'evaluation/monday/qwen17'], cwd=root, check=True)
(root / 'logs/qwen_completed.txt').write_text(time.strftime('%Y-%m-%dT%H:%M:%S%z'))
