"""Download the frozen Qwen checkpoint; runner independently verifies hashes."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
source = json.loads((root / 'evaluation/monday/qwen17/source.json').read_text())
snapshot_download(
    repo_id=source['repo'], revision=source['revision'],
    local_dir=root / 'models/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    max_workers=4,
)
