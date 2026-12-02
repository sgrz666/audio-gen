#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/hh2
# Only the four inspected, project-owned downloader processes.
for pid in 2075 3163 4835 5517; do
  if [ -r /proc/$pid/cmdline ] && tr '\0' ' ' < /proc/$pid/cmdline | grep -q '/hh2/scripts/cloud_prefetch.py'; then
    kill -TERM "$pid"
  fi
done
sleep 2
nohup env-qwen/bin/python -u scripts/cloud_modelscope_resume.py OpenMOSS-Team/MOSS-TTS-Realtime openmoss/MOSS-TTS-Realtime > logs/moss_ms_download.log 2>&1 </dev/null &
nohup env-qwen/bin/python -u scripts/cloud_modelscope_resume.py OpenMOSS-Team/MOSS-Audio-Tokenizer openmoss/MOSS-Audio-Tokenizer > logs/moss_codec_ms_download.log 2>&1 </dev/null &
nohup env-qwen/bin/python -u scripts/cloud_modelscope_resume.py IndexTeam/IndexTTS-2.5 IndexTeam/IndexTTS-2.5 > logs/index_ms_download.log 2>&1 </dev/null &
nohup env-qwen/bin/python -u scripts/cloud_modelscope_resume.py inclusionAI/Ming-3.0-tts-tiny inclusionAI/Ming-3.0-tts-tiny > logs/ming_tiny_ms_download.log 2>&1 </dev/null &
wait
