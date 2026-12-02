"""Instance telemetry every minute; flag stale work after 30 minutes.

This does not mistake low GPU usage during downloads for a hung GPU job.
Shutdown is performed by the orchestrator after results have been secured.
"""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path('/root/autodl-tmp/hh2')
LOG = ROOT / 'logs'
LOG.mkdir(exist_ok=True)
last_signature = None
last_change = time.monotonic()
while True:
    try:
        paths = list(LOG.glob('*.log')) + list((ROOT / 'evaluation').rglob('attempts.jsonl'))
        signature = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
        if signature != last_signature:
            last_change = time.monotonic()
            last_signature = signature
        stale = time.monotonic() - last_change
        row = {
            'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], text=True).strip(),
            'disk_free_GB': round(shutil.disk_usage(ROOT).free / 1e9, 2),
            'file_storage_mounted': Path('/root/autodl-fs').resolve().is_mount(),
            'seconds_since_log_progress': round(stale),
            'alert': 'NO_LOG_PROGRESS_30_MIN' if stale >= 1800 else None,
        }
        if row['disk_free_GB'] < 5:
            row['alert'] = 'LOCAL_DISK_BELOW_5GB'
        (LOG / 'health_latest.json').write_text(json.dumps(row, indent=2))
        with (LOG / 'health_history.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
    except Exception as exc:
        with (LOG / 'watchdog_errors.txt').open('a') as f:
            f.write(f'{datetime.datetime.now().isoformat()} {type(exc).__name__}: {exc}\n')
    time.sleep(60)
