#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f /root/autodl-fs/hh2/models/Zyphra__ZONOS3-Mini/hh2_verified.json ]; do sleep 30; done
/root/miniconda3/bin/python scripts/cloud_zonos_offline_cache.py
export FLA_TILELANG=0 ZONOS3_USE_TRAINING_SONIC_EXPERTS=0
source external/ZONOS3-Mini/servers/sgl/scripts/env.sh
export HF_HOME=/root/autodl-fs/hh2/hf-zonos-cache HF_HUB_OFFLINE=1
exec flock logs/gpu.lock env-zonos/bin/python -u scripts/run_cloud_zonos_reference.py 1
