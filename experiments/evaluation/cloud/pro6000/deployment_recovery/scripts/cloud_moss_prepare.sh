#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
cd /root/autodl-tmp/hh2
python -m venv --system-site-packages env-moss
env-moss/bin/pip install 'transformers==5.0.0' 'accelerate>=1.10.1' 'librosa==0.11.0' soundfile einops tiktoken scipy safetensors
env-moss/bin/pip freeze > logs/moss_environment.txt
