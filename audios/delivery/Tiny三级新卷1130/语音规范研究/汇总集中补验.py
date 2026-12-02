from pathlib import Path
import json,csv,statistics
from collections import Counter,defaultdict
p=Path(__file__).resolve().parent
base=p/'stability126'
timeline={r['id']:r for r in json.loads((base/'tiny/播放时间线.json').read_text(encoding='utf8'))}
def load(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
cohorts=defaultdict(list)
allrows=[]
def append(row,case,variant,seed,origin):
    match=row['字面一致']=='True'
    view='留出题' if case.startswith('L') else '历史原卷'
    tr=''.join(c for c in row['转写'] if c.isalnum())
    text=''.join(c for c in row['原文'] if c.isalnum())
    homophones=str.maketrans({'她':'他','它':'他','得':'的','地':'的'})
    same_homophone=not match and tr.translate(homophones)==text.translate(homophones)
    tag='一致' if match else ('他她它或的地得字形差异，读音另核' if same_homophone else '优先核听')
    allrows.append([case,row['角色'],view,variant,seed,row['原文'],row['转写'],tag,origin])
    cohorts[(view,variant,seed)].append(tag)
new=load(base/'tiny/逐段机器核验.csv')
assert len(new)==126
keep=set()
for row in new:
    r=timeline[row['编号']];case=r['id'].rsplit('_',1)[0];keep.add(case)
    append(row,case,r['variant'],r['seed'],'本轮')
for folder in (p/'Tiny首次生成',p.parent/'regression1130/tiny'):
    for r in load(folder/'逐段机器核验.csv'):
        if r['编号'] in keep:append(r,r['编号'],'adapted',17,'前轮')
assert len(allrows)==171
with (base/'三种子及原版逐段证据.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['题段','音色','题组','模型','种子','原文','转写','机器筛查','批次']);w.writerows(allrows)
lines=['# Tiny 集中补验结果','','36 段原版和 90 段微调版新增音频，与前次 45 段微调版种子 17 配对。历史原卷只比较三个种子。','','|题组|模型|种子|段数|转写逐字一致|限定字形差异|其余待核|','|---|---|---:|---:|---:|---:|---:|']
for (view,var,seed),tags in sorted(cohorts.items()):
    n=len(tags);same=tags.count('一致');flag=tags.count('优先核听')
    lines.append(f'|{view}|{var}|{seed}|{n}|{same}|{n-same-flag}|{flag}|')
lines+=['','所有转写均为机器筛查。词调、重音、关联句节奏和逗号前字尾仍需听核。不同输入长度不用于推断模型间速度差。生成耗时包含每段参考音频处理，排除权重加载、回传和人工审核。','']
for var in ('base','adapted'):
    rr=[r for r in timeline.values() if r['variant']==var]
    lines.append(f"- {var} 共 {len(rr)} 段，音频 {sum(r['seconds'] for r in rr):.1f} 秒，生成 {sum(r['wall_seconds'] for r in rr):.1f} 秒，整批生成时间与成音时长之比 {sum(r['wall_seconds'] for r in rr)/sum(r['seconds'] for r in rr):.2f}。")
(base/'集中补验结果.md').write_text('\n'.join(lines),encoding='utf8')
