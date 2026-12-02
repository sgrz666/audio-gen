#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
cd /root/autodl-tmp/hh2
python -m venv --system-site-packages env-ming-tiny
env-ming-tiny/bin/pip install 'transformers==4.46.3' 'accelerate==1.14.0' 'numpy==1.26.4' 'x-transformers==2.7.4' 'fla-core==0.4.2' 'einx==0.4.3' 'einops==0.8.2' loguru soundfile onnxruntime inflect safetensors scipy
env-ming-tiny/bin/pip freeze > logs/ming_tiny_environment.txt
