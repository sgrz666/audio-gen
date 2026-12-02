#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
/root/miniconda3/bin/python -m venv --system-site-packages env-audio8
env-audio8/bin/pip install --index-url https://mirrors.aliyun.com/pypi/simple -r external/Audio8_TTS/requirements.txt
env-audio8/bin/pip freeze > logs/audio8_environment.txt
source /etc/network_turbo >/dev/null 2>&1
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
env-qwen/bin/python -u scripts/cloud_prefetch.py Edge0/Audio8-TTS-Realistic-Air
