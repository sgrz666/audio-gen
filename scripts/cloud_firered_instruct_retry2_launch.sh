#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
/root/miniconda3/bin/python scripts/cloud_patch_firered_instruct.py
nohup flock logs/gpu.lock env-firered/bin/python -u scripts/run_cloud_firered_instruct_reference_retry2.py 1 > logs/firered_instruct_ref1_retry2.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-firered/bin/python run_cloud_firered_instruct_reference_retry2.py firered_instruct_sdpa_ref_1_retry2 > logs/firered_instruct_remaining_retry2.log 2>&1 < /dev/null &
