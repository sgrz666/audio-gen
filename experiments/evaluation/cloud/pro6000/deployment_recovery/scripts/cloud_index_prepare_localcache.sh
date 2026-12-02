#!/usr/bin/env bash
set -euo pipefail
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/hh2/external/index-tts
if [ -f /etc/network_turbo ]; then
  set +u
  source /etc/network_turbo >/dev/null 2>&1
  set -u
fi
export UV_CACHE_DIR=/root/autodl-tmp/hh2/uv-cache-index-local
export UV_PROJECT_ENVIRONMENT=/root/env-index
export UV_HTTP_TIMEOUT=600
export UV_HTTP_RETRIES=5
export NO_PROXY=pypi.org,files.pythonhosted.org,download.pytorch.org,download-r2.pytorch.org,mirrors.aliyun.com
uv sync --locked --no-dev --python 3.11
uv pip freeze --python /root/env-index/bin/python > /root/autodl-tmp/hh2/logs/index_environment.txt
