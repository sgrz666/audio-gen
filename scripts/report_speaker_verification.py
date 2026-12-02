"""Reconcile completed machine outputs and write an evidence-bounded report."""
import csv, json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'audit/speaker_verification'

def main():
    s=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    cross=json.loads((OUT/'cross_model_summary.json').read_text(encoding='utf-8'))
    profiles=json.loads((OUT/'cluster_profiles.json').read_text(encoding='utf-8'))
    manifest=[json.loads(x) for x in (ROOT/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    with (OUT/'anchor_matches.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==len(manifest)==s['samples']==7046
    assert len({r['sample_id'] for r in rows})==7046
    assert {r['sample_id'] for r in rows}=={r['sample_id'] for r in manifest}
    assert s['provisional_matches']+s['review']==7046
    assert all(r['training_ready']=='False' for r in rows)
    counts=Counter(reason for r in rows for reason in r['review_reasons'].split(';') if reason)
    known_conflicts=sum(r['original_label'] in s['anchor_labels'] and r['original_label']!=r['nearest_anchor_label'] for r in rows)
    lookup={r['sample_id']:r for r in rows}
    lines=['# 全量声纹筛查结果（2026-11-11）','',
           '已实际运行中文 CAM++ 全量声纹提取，并对定向复核子集运行 ERes2Net-base 交叉核验。尚未完成身份真值标注，不能报告识别准确率，也不能把机器聚类解释为真实人数。','',
           '## 全量结果','',
           f'- 输入与输出一一对应：{s["samples"]:,} 条。原数据、旧标签保持不变。',
           f'- 符合预设初筛条件且与旧标签一致：{s["provisional_matches"]:,} 条；待复核：{s["review"]:,} 条。',
           f'- 最近锚点标签不同于原标签：{s["original_label_disagreements"]:,} 条；其中原标签属于 MALE/FEMALE/NARRATOR 的有 {known_conflicts:,} 条。其余包含原未定身份等情况，不能全部叫做错标。',
           '- 下列原因会重叠，不能相加作为待复核总量：','']
    for reason,n in counts.items():lines.append(f'  - {reason}：{n:,} 条。')
    lines+=['','## 锚点的实际限制','']
    for sid,label in zip(s['anchors'],s['anchor_labels']):
        lines.append(f'- {label} / {sid}：裁剪后分析长度 {lookup[sid]["analyzed_duration_s"]} 秒。')
    lines+=['','女声与旁白锚点均不足 2 秒。当前匹配结果只能作为检索线索。下一步应从同簇较长录音中建立多条独立题目的参考，核验后替换或补充；不能用未经核验的高分样本直接扩充真值。','',
            '## 不预设人数的聚类','',f'使用至少 3 秒并去除完全相同音频后的 {s["cluster_samples"]:,} 条录音：','',
            '| 余弦距离阈值 | 簇数 | 至少 10 条录音的簇数 |','|---|---:|---:|']
    for t,v in s['cluster_sensitivity'].items():lines.append(f'| {t} | {v["clusters"]} | {v["clusters_at_least_10"]} |')
    lines+=['','这些数字受录音条件、语气、片段长度和阈值影响，不等于真实播音员数量。不能据此宣称已发现某个确定人数。','',
            '阈值 0.40 下最大的候选簇如下；时长与重复去除、片内换人等还需后续检查。','',
            '| 簇 | 片段数 | 涉及试卷数 | 原角色标签构成 | 中心样本 |','|---|---:|---:|---|---|']
    for p in profiles[:12]:lines.append(f'| {p["cluster"]} | {p["samples"]} | {len(p["exams"])} | {json.dumps(p["original_labels"],ensure_ascii=False)} | {p["center"]} |')
    lines+=['','## 第二种模型交叉核验','',
            f'定向选出 {cross["selected_samples"]} 条代表/异常/随机通过样本（包含 3 个原锚点）。排除锚点自匹配后，{cross["nonanchor_samples"]} 条中两模型最近锚点判断一致 {cross["nonanchor_agreements"]} 条、不一致 {cross["nonanchor_disagreements"]} 条。',
            '这是定向抽样，不能外推为全库一致率或准确率。两模型共用短锚点，一致也可能同时出错。','',
            '## 后续执行顺序','',
            '1. 在 review.html 核验主要簇中心、跨卷代表与三个原锚点，优先解决 cross_model_review.csv 中的冲突。结论记入 review_decisions.csv。',
            '2. 将真实身份 ID 与角色拆开保存；给已核验身份建立多条较长、不同题目的参考。',
            '3. 用已确认同人/异人配对校准阈值，重新跑全库；对高分通过项保留随机抽查。短片段回到长音频上下文，不硬归类。',
            '4. 再冻结目标三人、参考音频和跨卷数据分区，启动已制定的 TTS 零样本诊断。',
            '', '本轮全部 training_ready 仍为 false。文本校对、重复内容、分区和说话人身份确认尚未全部完成。','',
            '## 可复现材料','',
            '[方法与来源](README.md) · [逐条结果](anchor_matches.csv) · [复核试听页面](review.html) · [双模型对照](cross_model_review.csv) · [机器摘要](summary.json)','']
    (OUT/'结果报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'integrity_checks.json').write_text(json.dumps({'manifest_rows':len(manifest),'output_rows':len(rows),'unique_ids':len(lookup),'input_output_ids_match':True,'counts_reconcile':True,'training_ready_unchanged_false':True,'identity_accuracy_measured':False},indent=2),encoding='utf-8')
    print(json.dumps({'screening':s,'cross_model':cross,'reason_counts':dict(counts),'known_label_conflicts':known_conflicts},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
