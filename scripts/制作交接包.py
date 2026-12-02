from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import csv,hashlib,html,io,json,os,re,shutil,time,urllib.parse
from html.parser import HTMLParser
root=Path.cwd()
out=root/'delivery/团队交接'
pack=out/'汉语听力语音合成_团队交接.zip'
tmp=pack.with_suffix('.partial')
base='delivery/Tiny三级新卷1130'
latest=Path(base)/'语音规范研究/stability126'
if pack.exists():raise SystemExit('existing completed archive')
names=set();manifest=io.StringIO();cw=csv.writer(manifest);cw.writerow(['项目内相对路径','字节','SHA256'])
excluded_frag=('汇报','分享稿','分享会','项目纪事','presentation','briefing','build_slides','build_ppt','stability126/started')
excluded_dirs={'.git','__pycache__','.venv','node_modules','deps','scheduler_deps','cache','.range_parts','原实例归档','其他快照','snapshots','.cache','.pytest_cache','venv','队列快照','checkpoints_backup'}
exclude_names={'autodl_authorization.json','cloud_run_state.json','cloud_resume.sftp','cloud_reference.sftp','known_hosts','token','credentials','credentials.json','.env','d盘空间监测.json','归档覆盖.sqlite3'}
archive_ext=('.tar','.tar.gz','.tgz','.tar.bz2','.7z','.rar','.zip','.gz')
binary={'.pt','.pth','.bin','.safetensors','.onnx','.flac','.mp3','.mp4','.jpg','.jpeg','.png','.dll','.pyd','.so','.npy','.npz','.xlsx','.docx','.pdf','.wav','.parquet','.otf','.ttf'}
text_ext={'.txt','.md','.json','.csv','.jsonl','.html','.py','.ps1','.sh','.yaml','.yml','.toml','.ini','.cfg','.log','.sftp','.env','.xml','.js','.ts','.bat','.ipynb'}
sensitive=re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|(?:hf_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|ghp_[A-Za-z0-9]{35,})')
endpoint=re.compile(rb'(?:[\w.-]+\.)?seetacloud\.com',re.I)
credential=re.compile(rb'''(?i)(?:password|passwd|api_key|access_token)\s*[:=]\s*["']([^"'\s]{7,})["']''')
skips=[];links=[];required=set();transformed=0
class Sources(HTMLParser):
    def handle_starttag(self,tag,attrs):
        if tag not in ('audio','source','img','script','link'):return
        for k,v in attrs:
            if k in ('src','href') and v and not v.startswith(('data:','http:','https:','//','#','blob:','file:')):self.refs.append(v)
def allow(f,name):
    l=name.lower()
    if any(x in l for x in excluded_frag) or f.name.lower() in exclude_names:return False
    if any(x.lower() in l for x in ('autodl_hh2_rsa','账户余额','归档覆盖核验','关机命令成功','云端只读盘点','cloud_bootstrap.tar')):return False
    if f.suffix.lower() in {'.pptx','.ppt','.key','.err','.tmp','.partial','.sqlite3','.pyc','.pyo','.pem','.sftp'}:return False
    if l.endswith(archive_ext):
        return l.startswith('data/考试数据/') or name in ('research/HSK3.0官方样题.zip','语音评价Skill_20261109.zip') or (l.startswith('research/public_hsk/h') and l.endswith('.rar'))
    if f.suffix.lower()=='.docx' and not (name.startswith('data/') or f.name.startswith(('readme','任务书'))):return False
    return True
def add(z,f,name=None):
    global transformed
    name=name or f.relative_to(root).as_posix()
    if name in names or not allow(f,name) or f.is_symlink():return
    data=None
    if f.suffix.lower() in text_ext and f.stat().st_size<90*1024**2:
        data=f.read_bytes()
        if sensitive.search(data):skips.append(name);return
        if credential.search(data):
            data=credential.sub(lambda m:m.group(0).replace(m.group(1),b'REPLACE_WITH_OWN_VALUE'),data)
        if endpoint.search(data):data=endpoint.sub(b'gpu-host.example.invalid',data)
        if f.suffix.lower()=='.html' and name.startswith(base+'/'):
            parser=Sources();parser.refs=[];parser.feed(data.decode('utf-8-sig',errors='replace'))
            for v in parser.refs:
                rel=urllib.parse.unquote(v.split('#')[0].split('?')[0])
                if rel:links.append((name,os.path.normpath(str(Path(name).parent/rel)).replace('\\','/')))
    compression=ZIP_STORED if f.suffix.lower() in {'.zip','.rar','.pt','.pth','.bin','.safetensors','.onnx','.mp3','.flac','.png','.jpg','.mp4','.npz','.pdf','.docx'} else ZIP_DEFLATED
    h=hashlib.sha256();sz=0
    from zipfile import ZipInfo
    zi=ZipInfo.from_file(f,name,strict_timestamps=False);zi.compress_type=compression;zi._compresslevel=1
    with z.open(zi,'w',force_zip64=True) as dest:
        if data is not None:dest.write(data);h.update(data);sz=len(data)
        else:
            with f.open('rb') as src:
                while chunk:=src.read(4*1024**2):dest.write(chunk);h.update(chunk);sz+=len(chunk)
    cw.writerow([name,sz,h.hexdigest()]);names.add(name)
def tree(z,rel):
    d=root/rel
    if not d.exists():return
    for path,ds,fs in os.walk(d):
        ds[:]=sorted(s for s in ds if s not in excluded_dirs and not s.startswith('.git') and not (Path(path)/s).is_symlink() and not any(x in s for x in ('汇报','分享稿')))
        for n in sorted(fs):add(z,Path(path)/n)
if shutil.disk_usage(root).free<40*1024**3:raise SystemExit('insufficient staging space')
if tmp.exists():
    with ZipFile(tmp) as previous:
        for item in previous.infolist():
            if item.filename in ('文件校验清单.csv','团队交接必读.md'):raise RuntimeError('finalization already started')
            with previous.open(item) as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
            names.add(item.filename);cw.writerow([item.filename,item.file_size,digest])
    print('resumed verified entries',len(names),flush=True)
with ZipFile(tmp,'a' if tmp.exists() else 'w',allowZip64=True,compresslevel=1) as z:
    for f in root.iterdir():
        if f.is_file() and f.suffix.lower() in ('.md','.json','.zip','.docx'):add(z,f)
    for rel in ['data','app','scripts','research','audit','evaluation','review_skill_candidate','external','models/Ming-3.0-tts-0.5b','models/asr','models/speaker','.local_packages','delivery/云端保全与集中训练']:
        tree(z,rel);print(rel,len(names),flush=True)
    for f in (root/'delivery').iterdir():
        if f.is_file() and f.suffix.lower() in {'.csv','.md','.json'}:add(z,f)
    for f in (root/'delivery/12月3日导师汇报').glob('*.csv'):
        add(z,f,'技术验收/'+f.name)
    while not (root/latest/'集中补验结果.md').is_file() or not (root/latest/'听核/听核.html').is_file():time.sleep(10)
    tree(z,base)
    req=['app/exam_pipeline.py','app/ming_segment.py','models/Ming-3.0-tts-0.5b/model.safetensors',*[f'research/public_hsk/首尾缺字修复/{role}_best.pt' for role in 'ABC'],*[f'delivery/云端保全与集中训练/本轮训练与验证成果/tiny_training_1129/{role}/candidate.pt' for role in 'ABC'],latest.as_posix()+'/本地验收.json',latest.as_posix()+'/听核/听核.html',latest.as_posix()+'/集中补验结果.md']
    assert set(req)<=names,set(req)-names
    bad=[(s,t) for s,t in links if t not in names and (Path(t).suffix.lower() in {'.wav','.mp3','.ogg','.png','.js','.css'})]
    if bad:
        (out/'媒体核查.json').write_text(json.dumps(bad,ensure_ascii=False,indent=2),encoding='utf8')
        raise RuntimeError('missing project media: '+str(bad[:2]))
    z.writestr('文件校验清单.csv',manifest.getvalue().encode('utf-8-sig'),compress_type=ZIP_DEFLATED)
    z.writestr('团队交接必读.md',(out/'团队交接必读.md').read_bytes())
    print('files',len(names),'media refs',len(links),'excluded secret files',len(skips),flush=True)
with ZipFile(tmp) as z:
    bad=z.testzip()
    if bad:raise RuntimeError(bad)
tmp.rename(pack)
print('DONE',pack.stat().st_size,flush=True)

