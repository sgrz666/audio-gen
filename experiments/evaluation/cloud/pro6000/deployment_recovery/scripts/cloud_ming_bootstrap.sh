#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
export HF_HUB_DISABLE_XET=1
cd /root/autodl-tmp/hh2
mkdir -p logs
python -m venv --system-site-packages env-ming
env-ming/bin/pip install 'transformers==4.46.3' 'accelerate==1.3.0' 'soundfile==0.12.1' 'x_transformers==2.9.2' 'diffusers==0.33.0' onnxruntime inflect einops loguru
if [ -f /etc/network_turbo ]; then
    set +u
    source /etc/network_turbo >/dev/null 2>&1
    set -u
fi
env-ming/bin/python scripts/cloud_download_ming.py
env-ming/bin/pip freeze > logs/ming_environment.txt
env-ming/bin/python -u scripts/run_monday_ming.py > logs/ming_generation.log 2>&1
env-ming/bin/python scripts/summarize_monday_audio.py --run-dir evaluation/monday/ming05
env-ming/bin/python scripts/check_monday_signal.py --run-dir evaluation/monday/ming05
date -Iseconds > logs/ming_completed.txt
