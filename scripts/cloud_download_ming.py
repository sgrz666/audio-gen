"""Fetch frozen native Ming weights, not the larger variant or demo files."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
source = json.loads((root / 'evaluation/monday/ming05/source.json').read_text())
snapshot_download(
    repo_id=source['model_repo'], revision=source['model_revision'],
    local_dir=root / 'models/Ming-3.0-tts-0.5b',
    allow_patterns=['*.json', '*.safetensors', '*.onnx', '*.txt', '*.model', '*.py', '*.tiktoken'],
    max_workers=4,
)
