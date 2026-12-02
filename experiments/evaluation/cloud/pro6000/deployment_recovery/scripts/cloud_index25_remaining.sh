#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f evaluation/monday/index25_ref_1_retry1/attempts.jsonl ] || [ "$(wc -l < evaluation/monday/index25_ref_1_retry1/attempts.jsonl)" -lt 36 ]; do
  if [ -f evaluation/monday/index25_ref_1_retry1/load_failure.txt ]; then exit 1; fi
  sleep 10
done
/root/miniconda3/bin/python -c "import json;from pathlib import Path;r=[json.loads(x) for x in Path('evaluation/monday/index25_ref_1_retry1/attempts.jsonl').read_text().splitlines()];assert len(r)==36 and all(x['runtime_status']=='generated' for x in r)"
for n in 2 3; do flock logs/gpu.lock /root/env-index/bin/python -u scripts/run_cloud_index25_reference_retry1.py "$n"; done
