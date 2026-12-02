#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -f /root/autodl-fs/hh2/models/FireRedTeam__FireRedTTS3/hh2_verified.json ]; do
  sleep 30
done
exec flock logs/gpu.lock env-firered/bin/python -u scripts/run_cloud_firered_reference.py 1
