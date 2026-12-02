#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
while [ ! -s logs/index_environment.txt ]; do sleep 30; done
exec flock logs/gpu.lock /root/env-index/bin/python -u scripts/run_cloud_index_reference.py 1
