#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
export PIP_NO_CACHE_DIR=1
cd /root/autodl-tmp/hh2
python -m pip install uv
if [ -f /etc/network_turbo ]; then
  set +u
  source /etc/network_turbo >/dev/null 2>&1
  set -u
fi
if [ ! -d external/ZONOS3-Mini-windows-checkout ]; then
  mv external/ZONOS3-Mini external/ZONOS3-Mini-windows-checkout
  git clone --no-hardlinks external/ZONOS3-Mini-windows-checkout external/ZONOS3-Mini
  git -C external/ZONOS3-Mini remote set-url origin https://github.com/Zyphra/ZONOS3-Mini.git
fi
cd external/ZONOS3-Mini
git submodule update --init third_party/fusealign-multilingual
export UV_CACHE_DIR=/root/autodl-fs/hh2/uv-cache
export UV_PROJECT_ENVIRONMENT=/root/autodl-tmp/hh2/env-zonos
export UV_HTTP_TIMEOUT=120
uv sync --locked --package zonos3-sgl --no-dev --python /root/miniconda3/bin/python
uv pip freeze --python /root/autodl-tmp/hh2/env-zonos/bin/python > /root/autodl-tmp/hh2/logs/zonos_environment.txt
