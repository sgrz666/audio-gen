#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
cd /root/autodl-tmp/hh2
python -m venv --system-site-packages env-m5
env-m5/bin/pip install 'transformers==4.57.6' 'accelerate==1.13.0' 'huggingface-hub==0.36.0' 'numpy==1.26.4' 'soundfile==0.13.1' 'librosa==0.11.0' 'einops==0.8.1' 'scipy==1.15.3' 'numba==0.62.1' 'llvmlite==0.45.1' 'WeTextProcessing==1.3.0' 'pynini==2.1.7' opencc-python-reimplemented
env-m5/bin/pip freeze > logs/m5_environment.txt
