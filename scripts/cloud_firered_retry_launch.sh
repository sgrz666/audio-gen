#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
/root/miniconda3/bin/python scripts/cloud_mark_firered_invalid.py
nohup flock logs/gpu.lock env-firered/bin/python -u scripts/run_cloud_firered_reference_retry1.py 1 > logs/firered_ref1_retry1.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-firered/bin/python run_cloud_firered_reference_retry1.py firered_base_sdpa_ref_1_retry1 > logs/firered_remaining_retry1.log 2>&1 < /dev/null &
nohup flock logs/gpu.lock env-firered/bin/python -u scripts/run_cloud_firered_instruct_reference.py 1 > logs/firered_instruct_ref1.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-firered/bin/python run_cloud_firered_instruct_reference.py firered_instruct_sdpa_ref_1_retry1 > logs/firered_instruct_remaining.log 2>&1 < /dev/null &
