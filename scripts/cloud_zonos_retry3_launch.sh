#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
export PATH=/root/autodl-tmp/hh2/env-zonos/bin:$PATH
export ZONOS3_FLASHINFER_USE_TENSOR_CORES=0
export FLA_TILELANG=0 ZONOS3_USE_TRAINING_SONIC_EXPERTS=0
source external/ZONOS3-Mini/servers/sgl/scripts/env.sh
export HF_HOME=/root/autodl-fs/hh2/hf-zonos-cache HF_HUB_OFFLINE=1
command -v ninja
command -v nvcc
nohup flock logs/gpu.lock env-zonos/bin/python -u scripts/run_cloud_zonos_reference_retry3.py 1 > logs/zonos_ref1_retry3.log 2>&1 < /dev/null &
nohup /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-zonos/bin/python run_cloud_zonos_reference_retry3.py zonos3_ref_1_retry3 > logs/zonos_remaining_retry3.log 2>&1 < /dev/null &
