#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
if [ -e /proc/11829/cmdline ]; then
  tr '\0' ' ' < /proc/11829/cmdline | grep -q 'uv sync --locked --no-dev --python 3.11'
  kill -TERM 11829
  while [ -e /proc/11829 ]; do sleep 1; done
fi
mkdir -p uv-cache-index-local
cp -a /root/autodl-fs/hh2/uv-cache-index/. uv-cache-index-local/
exec bash scripts/cloud_index_prepare_localcache.sh
