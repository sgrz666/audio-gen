#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f /root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-TTS-v1.5/hh2_verified.json ] || [ ! -f /root/autodl-fs/hh2/models/OpenMOSS-Team__MOSS-Audio-Tokenizer/hh2_verified.json ]; do sleep 30; done
exec flock logs/gpu.lock env-moss/bin/python -u scripts/run_cloud_moss8_reference.py 1
