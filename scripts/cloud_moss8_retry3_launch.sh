#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
nohup flock logs/gpu.lock env-moss/bin/python -u scripts/run_cloud_moss8_reference_retry3.py 1 > logs/moss8_ref1_retry3.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-moss/bin/python run_cloud_moss8_reference_retry3.py moss8_ref_1_retry3 > logs/moss8_remaining_retry3.log 2>&1 < /dev/null &
