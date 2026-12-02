from pathlib import Path
import shutil,hashlib,json
r=Path('/root/autodl-tmp/hh2');src=r/'external/FireRedTTS3-sdpa';dst=r/'external/FireRedTTS3-instruct-compat'
assert not dst.exists();shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','.git'))
p=dst/'fireredtts3/core.py';before=p.read_bytes();s=before.decode();old='seg, seg_sr, _ = super().generate_tts(';assert s.count(old)==1;s=s.replace(old,'seg, seg_sr = super().generate_tts(');p.write_text(s)
(r/'logs/firered_instruct_return_adapter.json').write_text(json.dumps({'source':str(src),'destination':str(dst),'change':'Unpack two return values from official underlying generate_tts; no model or decoding changes','before_sha256':hashlib.sha256(before).hexdigest(),'after_sha256':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2))
