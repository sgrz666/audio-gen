#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
/root/miniconda3/bin/python -u scripts/cloud_modelscope_fresh.py OpenMOSS-Team/MOSS-TTS-v1.5 openmoss/MOSS-TTS-v1.5 > logs/moss8_modelscope.log 2>&1 &
/root/miniconda3/bin/python -u scripts/cloud_modelscope_fresh.py OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 openmoss/MOSS-TTS-Local-Transformer-v1.5 > logs/moss4_modelscope.log 2>&1 &
/root/miniconda3/bin/python -u scripts/cloud_modelscope_fresh.py OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 openmoss/MOSS-Audio-Tokenizer-v2 > logs/moss_codec2_modelscope.log 2>&1 &
/root/miniconda3/bin/python -u scripts/cloud_modelscope_fresh.py Qwen/Qwen3-TTS-12Hz-1.7B-Base Qwen/Qwen3-TTS-12Hz-1.7B-Base > logs/qwen_base_modelscope.log 2>&1 &
wait
