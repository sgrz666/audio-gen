#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
/root/miniconda3/bin/python -m venv --system-site-packages env-firered
# Install common dependencies first; attention backend compatibility is checked separately.
env-firered/bin/pip install --index-url https://mirrors.aliyun.com/pypi/simple torchcodec==0.7.0 transformers==5.6.2 einops==0.8.2 dotenv regex wetext fasttext faster-whisper soundfile
env-firered/bin/pip freeze > logs/firered_environment_partial.txt
