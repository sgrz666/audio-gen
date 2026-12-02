#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f /root/autodl-fs/hh2/models/ASLP-lab__M5-TTS-50M-VoiceClone/hh2_verified.json ]; do
  sleep 30
done
exec flock logs/gpu.lock env-m5/bin/python -u scripts/run_cloud_m5_reference.py 1
