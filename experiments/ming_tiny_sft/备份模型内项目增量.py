from pathlib import Path
import concurrent.futures,importlib.util,json,shlex,time
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('archive',here/'流式归档.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
work='/root/autodl-tmp/hh2_recovery1129'
roots=['/root/autodl-fs/hh2/models','/root/autodl-tmp/hh2/models']
expected={('shared_' if '/autodl-fs/' in root else 'instance_')+name for root in roots for name in archive.children(root)}
deadline=time.monotonic()+7200
while expected:
 for label in sorted(expected.copy()):
  if archive.remote('test -s '+shlex.quote(work+'/'+label+'.json')+' && echo yes || true')!='yes':continue
  obj=json.loads(archive.remote('cat '+shlex.quote(work+'/'+label+'.json')))
  archive.save((obj['root'],label,work+'/'+label+'.keep'))
  (archive.out/(label+'.public-and-custom.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
  expected.remove(label)
 if expected:
  if time.monotonic()>deadline:raise TimeoutError(sorted(expected))
  time.sleep(8)
archive.save(('/root/autodl-tmp','hh2_recovery1129'))
