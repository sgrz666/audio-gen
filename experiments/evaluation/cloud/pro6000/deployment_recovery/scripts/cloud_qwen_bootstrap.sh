#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
export HF_HUB_DISABLE_XET=1
cd /root/autodl-tmp/hh2
mkdir -p logs
python -m venv --system-site-packages env-qwen
env-qwen/bin/pip install 'transformers==4.57.3' 'accelerate==1.12.0' librosa soundfile sox onnxruntime einops
env-qwen/bin/pip install --no-deps -e external/Qwen3-TTS
if [ -f /etc/network_turbo ]; then
    set +u
    source /etc/network_turbo >/dev/null 2>&1
    set -u
fi
env-qwen/bin/python scripts/cloud_download_qwen.py
env-qwen/bin/pip freeze > logs/qwen_environment.txt
env-qwen/bin/python -u scripts/run_monday_qwen.py > logs/qwen_generation.log 2>&1
env-qwen/bin/python scripts/summarize_monday_audio.py --run-dir evaluation/monday/qwen17
env-qwen/bin/python scripts/check_monday_signal.py --run-dir evaluation/monday/qwen17
date -Iseconds > logs/qwen_completed.txt
