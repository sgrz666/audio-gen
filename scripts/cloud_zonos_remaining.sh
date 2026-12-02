#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
export FLA_TILELANG=0 ZONOS3_USE_TRAINING_SONIC_EXPERTS=0
source external/ZONOS3-Mini/servers/sgl/scripts/env.sh
export HF_HOME=/root/autodl-fs/hh2/hf-zonos-cache HF_HUB_OFFLINE=1
exec /root/miniconda3/bin/python scripts/cloud_reference_continuation.py /root/autodl-tmp/hh2/env-zonos/bin/python run_cloud_zonos_reference.py zonos3_ref_1
