#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60
env-ming/bin/python scripts/cloud_download_ming.py
flock logs/gpu.lock env-ming/bin/python -u scripts/run_monday_ming.py > logs/ming_generation.log 2>&1
env-ming/bin/python scripts/summarize_monday_audio.py --run-dir evaluation/monday/ming05
env-ming/bin/python scripts/check_monday_signal.py --run-dir evaluation/monday/ming05
date -Iseconds > logs/ming_completed.txt
