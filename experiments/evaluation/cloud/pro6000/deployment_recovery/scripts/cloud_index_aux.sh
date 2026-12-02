#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
set +u
source /etc/network_turbo >/dev/null 2>&1
set -u
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py facebook/w2v-bert-2.0 --allow '*.json' --allow '*.safetensors' > logs/index_aux_w2v.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py amphion/MaskGCT --allow semantic_codec/model.safetensors > logs/index_aux_codec.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py funasr/campplus --allow campplus_cn_common.bin > logs/index_aux_campplus.log 2>&1 &
env-qwen/bin/python -u scripts/cloud_prefetch_strict.py nvidia/bigvgan_v2_22khz_80band_256x --allow config.json --allow bigvgan_generator.pt > logs/index_aux_bigvgan.log 2>&1 &
wait
