#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f /root/autodl-fs/hh2/models/Qwen__Qwen3-TTS-12Hz-1.7B-Base/hh2_verified.json ]; do
  sleep 30
done
exec flock logs/gpu.lock env-qwen/bin/python -u scripts/run_cloud_qwen_reference.py 1
