#!/usr/bin/env bash
set -uo pipefail
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/hh2
if [ -f /etc/network_turbo ]; then source /etc/network_turbo >/dev/null 2>&1; fi
mkdir -p external logs
for item in OpenMOSS/MOSS-TTS index-tts/index-tts ASLP-lab/M5-TTS fishaudio/fish-speech FireRedTeam/FireRedTTS3 Edge0-AI/Audio8_TTS; do
  name=${item##*/}
  if [ ! -d "external/$name/.git" ]; then
    timeout 180 git clone --depth 1 "https://github.com/$item.git" "external/$name" > "logs/clone_$name.log" 2>&1
    clone_status=$?
    printf '%s %s %s\n' "$(date -Iseconds)" "$item" "$clone_status" >> logs/source_preparation_status.txt
  fi
  if [ -d "external/$name/.git" ]; then git -C "external/$name" rev-parse HEAD > "logs/revision_$name.txt"; fi
done
