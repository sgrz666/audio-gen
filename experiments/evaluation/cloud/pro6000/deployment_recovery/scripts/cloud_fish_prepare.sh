#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/hh2
apt-get install -y portaudio19-dev
python -m venv --system-site-packages env-fish
printf '%s\n' 'protobuf>=3.20.0,<6.0.0' > logs/fish_dependency_overrides.txt
export UV_CACHE_DIR=/root/autodl-fs/hh2/uv-cache
export UV_HTTP_TIMEOUT=120
uv pip install --python env-fish/bin/python --overrides logs/fish_dependency_overrides.txt -e external/fish-speech --index-url https://mirrors.aliyun.com/pypi/simple
env-fish/bin/pip freeze > logs/fish_environment.txt
