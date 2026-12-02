"""Windows loading compatibility: official safetensors pread backend, unchanged weights."""
import functools,json,runpy
from pathlib import Path
import safetensors.torch
R=Path(__file__).resolve().parents[1]
original=safetensors.torch.load_file
safetensors.torch.load_file=functools.partial(original,backend='pread')
(R/'evaluation/monday/voxcpm2/loading_override.json').write_text(json.dumps({'backend':'pread','reason':'Windows mmap commit error 1455','weights_modified':False,'generation_parameters_changed':False,'prior_failure':'load_failure.txt'},indent=2),encoding='utf-8')
runpy.run_path(str(R/'scripts/run_monday_voxcpm.py'),run_name='__main__')
