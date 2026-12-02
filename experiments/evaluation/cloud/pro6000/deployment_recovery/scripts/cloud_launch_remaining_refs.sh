#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-moss/bin/python run_cloud_moss4_reference.py moss4_ref_1 > logs/moss4_remaining.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-firered/bin/python run_cloud_firered_reference.py firered_base_sdpa_ref_1 > logs/firered_remaining.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-m5/bin/python run_cloud_m5_reference.py m5_clone_ref_1 > logs/m5_clone_remaining.log 2>&1 < /dev/null &
