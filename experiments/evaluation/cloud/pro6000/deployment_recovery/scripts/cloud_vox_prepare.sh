#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
cd /root/autodl-tmp/hh2
python -m venv --system-site-packages env-vox
env-vox/bin/pip install --no-deps voxcpm==2.0.3
env-vox/bin/pip install 'transformers==5.22.2' einops inflect addict wetext modelscope 'datasets>=3,<4' simplejson sortedcontainers soundfile librosa argbind safetensors
env-vox/bin/pip freeze > logs/vox_environment.txt
