#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
set +u
source /etc/network_turbo >/dev/null 2>&1
set -u
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py OpenMOSS-Team/MOSS-TTS-v1.5 --revision cdd3b911b1585e3f2dbc7775ef10f9926f58850a --allow '*.json' --allow '*.safetensors' --allow '*.py' --allow '*.txt' --allow '*.model' > logs/moss8_download.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 --revision be7766a6735b98bd793f7c79fb720b4d0f5d13b8 --allow '*.json' --allow '*.safetensors' --allow '*.py' --allow '*.txt' --allow '*.model' > logs/moss4_download.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 --revision f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169 --allow '*.json' --allow '*.safetensors' --allow '*.py' --allow '*.txt' --allow '*.model' > logs/moss_codec2_download.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py Qwen/Qwen3-TTS-12Hz-1.7B-Base --revision fd4b254389122332181a7c3db7f27e918eec64e3 --allow '*.json' --allow '*.safetensors' --allow '*.py' --allow '*.txt' --allow '*.model' > logs/qwen_base_download.log 2>&1 &
wait
