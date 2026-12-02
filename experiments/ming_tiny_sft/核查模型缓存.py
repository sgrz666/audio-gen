"""Conservatively classify model files; project additions and unknowns are archived."""
import concurrent.futures,hashlib,json,os
from pathlib import Path
work=Path('/root/autodl-tmp/hh2_recovery1129')
work.mkdir(exist_ok=True)
roots=[Path('/root/autodl-fs/hh2/models'),Path('/root/autodl-tmp/hh2/models')]
def crawl(args):
 root,folder=args
 label=('shared_' if 'autodl-fs' in str(root) else 'instance_')+folder.name
 source=folder/'hh2_source.json'
 s=json.loads(source.read_text()) if source.exists() else {}
 files={x.get('file',x.get('rfilename')):x for x in s.get('files',[]) if isinstance(x,dict)}
 repo=s.get('repo') or {'BreezeBlue__Breeze-TTS-2':'BreezeBlue/Breeze-TTS-2','Ming-3.0-tts-0.5b':'inclusionAI/Ming-3.0-tts-0.5B','Qwen3-TTS-12Hz-1.7B-CustomVoice':'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'}.get(folder.name)
 keep=[];excluded=[]
 for path in sorted(folder.rglob('*')):
  rel=path.relative_to(folder).as_posix()
  if path.is_dir() and not path.is_symlink():continue
  rec=files.get(rel,{})
  digest=rec.get('sha256') or (rec.get('lfs') or {}).get('sha256')
  rev=s.get('revision')
  metadata=folder/'.cache/huggingface/download'/(rel+'.metadata')
  if metadata.is_file() and not digest:
   f=metadata.read_text(errors='replace').splitlines()
   if len(f)>=2:rev,digest=f[:2]
  size=path.lstat().st_size
  if (not path.is_symlink() and size>=1024*1024 and path.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors','.bin','.onnx','.model'} and repo and rev and digest and len(digest)==64):
   with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
   if actual==digest:
    excluded.append(dict(path=rel,bytes=size,repo=repo,revision=rev,sha256=actual));continue
  keep.append(rel)
 (work/(label+'.keep')).write_bytes(b''.join(os.fsencode(r)+b'\0' for r in keep))
 (work/(label+'.json')).write_text(json.dumps(dict(root=str(folder),label=label,excluded=excluded,keep=keep),ensure_ascii=True))
 print(label,len(keep),len(excluded),flush=True)

crawl((Path('/root'),Path('/root/hh2-moss8-cache')))
p=work/'instance_hh2-moss8-cache.keep'
p.write_bytes(b''.join(b'hh2-moss8-cache/'+x+b'\0' for x in p.read_bytes().split(b'\0') if x))
