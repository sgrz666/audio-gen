import csv,hashlib,json,sys,tempfile,wave
from pathlib import Path
p=Path(__file__).resolve().parent
src=Path("evaluation/六等级候选模型复测/核查新增录音.py")
env={"__file__":str(src)}
exec(src.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
for folder,expected in [(p/"Tiny首次生成",36),(p.parent/"regression1130/tiny",45)]:
    if not (folder/"播放时间线.json").exists():continue
    timeline=json.loads((folder/"播放时间线.json").read_text(encoding="utf8"))
    assert len(timeline)==expected
    results=[]
    with tempfile.TemporaryDirectory() as temp,wave.open(str(folder/"三音色样卷.wav")) as w:
        sr=w.getframerate()
        for row in timeline:
            i=round(sr*row['start']);n=round(sr*row['seconds'])
            assert 0<=i<i+n<=w.getnframes()
            w.setpos(i);buf=w.readframes(n);path=Path(temp)/'clip.wav'
            with wave.open(str(path),'wb') as clip:
                clip.setparams(w.getparams());clip.writeframes(buf)
            tr=env['transcribe'](path)
            results.append([row['id'],row['role'],row['text'],tr,env['norm'](tr)==env['norm'](row['text']),row['seconds'],row['fragments'],hashlib.sha256(buf).hexdigest()])
    with (folder/'逐段机器核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['编号','角色','原文','转写','字面一致','秒','模型分段数','PCM_SHA256']);writer.writerows(results)
    print(expected,sum(r[4] for r in results),flush=True)
