    from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import hashlib, csv, io, shutil
root=Path.cwd()
final=root/'delivery/团队交接/汉语听力语音合成_团队交接.zip'
stage=final.with_suffix('.finalizing')
assert not stage.exists()
final.rename(stage)
folder=root/'evaluation/cloud/pro6000/experimental_adaptation'
files=[(f,f.relative_to(root).as_posix()) for f in sorted(folder.glob('voxcpm2_cluster*_verified.tar.gz'))]
doc=root/'delivery/11月16日阶段汇报/项目经验_问题定位与解决方案.docx'
files.append((doc,'技术验收/'+doc.name))
assert len(files)==3
digests={}
with ZipFile(stage,'a',allowZip64=True) as z:
    for f,name in files:
        assert name not in z.namelist()
        h=hashlib.sha256()
        with f.open('rb') as src,z.open(name,'w',force_zip64=True) as dest:
            while buf:=src.read(4*1024**2):h.update(buf);dest.write(buf)
        digests[name]=h.hexdigest()
    data=io.StringIO();w=csv.writer(data);w.writerow(['文件','字节','SHA256'])
    for f,name in files:w.writerow([name,f.stat().st_size,digests[name]])
    z.writestr('历史权重补充校验清单.csv',data.getvalue().encode('utf-8-sig'))
with ZipFile(stage) as z:
    assert len(z.namelist())==len(set(z.namelist()))
    assert not any(n.lower().endswith(('.pptx','.ppt')) or '汇报' in n for n in z.namelist())
    for name,digest in digests.items():
        with z.open(name) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    assert z.read('历史权重补充校验清单.csv')==data.getvalue().encode('utf-8-sig')
    print(len(z.infolist()),stage.stat().st_size,flush=True)
stage.rename(final)
