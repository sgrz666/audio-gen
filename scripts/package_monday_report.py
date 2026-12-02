"""Package the report and its local media dependencies without model weights."""
import hashlib,json,zipfile,datetime
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
R=Path(__file__).resolve().parents[1];O=R/'delivery';O.mkdir(exist_ok=True)
roots=['research/导师汇报.html','research/导师汇报稿.md','research/阶段评估_实际基线.md',
       'research/周一汇报阶段目标.md','research/周一交付验收核对.md','research/1112新模型复查.md','research/多模型与实时性对照计划.md',
       'audit/summary.json','audit/speaker_verification/summary.json',
       'audit/multireference/references.json','audit/multireference/summary.json',
       'audit/multireference/changed_cross_model.csv','audit/multireference/changed_cross_model_summary.json',
       'evaluation/monday/protocol.json','evaluation/monday/cases.jsonl','evaluation/monday/model_source.json',
       'evaluation/monday/weight_verification.json','evaluation/monday/execution_status.json',
       'evaluation/monday/data_claim_checks.json','evaluation/monday/deliverable_checks.json',
       'evaluation/monday/coverage_audit.json','evaluation/monday/asr_status.json',
       'evaluation/monday/pread_seed_fixed.log','evaluation/monday/asr_completion_run.log']
roots += ['evaluation/monday/comparison.html','evaluation/monday/comparison_snapshot.json',
          'scripts/run_monday_ming.py','scripts/run_monday_voxcpm.py','scripts/run_monday_voxcpm_pread.py',
          'scripts/transcribe_monday_audio.py','scripts/build_asr_screening.py',
          'scripts/summarize_monday_audio.py','scripts/check_monday_signal.py','scripts/build_monday_comparison.py']
roots += [str(p.relative_to(R)).replace('\\','/') for folder in ['evaluation/monday/voxcpm2','evaluation/monday/voxcpm2_failed_seed_api','evaluation/monday/ming05'] for p in (R/folder).iterdir() if p.is_file()]
class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src') and v:self.urls.append(v)
pending=[(R/p).resolve() for p in roots];files=set()
while pending:
    p=pending.pop()
    if p in files:continue
    assert p.is_relative_to(R) and p.is_file(),f'Missing or outside-workspace dependency: {p}'
    files.add(p)
    if p.suffix.lower()=='.html':
        parser=Links();parser.feed(p.read_text(encoding='utf-8'))
        for u in parser.urls:
            parts=urlsplit(u)
            if not parts.scheme and parts.path:pending.append((p.parent/unquote(parts.path)).resolve())
manifest={'created_at':datetime.datetime.now().astimezone().isoformat(),'scope':'Report, all linked local media, selected evidence. Source dataset/model weights excluded. Single-user full-batch listening completed; formal MOS not measured; slide visual review pending.',
          'files':{p.relative_to(R).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}}
readme='''周一导师汇报离线包

解压后打开 research/导师汇报.html；保留目录结构。
双模型全部样音与听审意见导出：evaluation/monday/comparison.html
VoxCPM2 机器差异听审：evaluation/monday/voxcpm2/asr_screening.html
Ming 机器初筛：evaluation/monday/ming05/asr_screening.html
说话人分歧：audit/multireference/disagreements.html

两个模型各 36 条固定开发样音已生成并完成机器转写，共 72 条。
用户已听完全部 72 条，确认 VoxCPM2 两条错误、Ming 全部读对；属于单人非盲听审，不代表生产零错误率。
机器初筛和文件检查不等于人工质量验收。正式说话人身份与页面渲染核验仍待完成。
HTML 链接依赖已完整收集；Markdown 中的文字路径可能指向未打包的完整项目资料。
模型权重与原始压缩数据未包含，不能单靠本包重新推理或复算全部数据审计。
manifest.json 记录本包每个来源文件的大小与 SHA256。
'''
target=O/'导师汇报_2026-11-16_工作包.zip'
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):z.write(p,p.relative_to(R).as_posix())
    z.writestr('打开说明.txt',readme);z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for name,meta in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==meta['sha256']
result={'archive':str(target),'source_files':len(files),'bytes':target.stat().st_size,'archive_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'crc_and_all_payload_hashes':'passed','rendered_visual_review':'slide rendering pending; comparison playback user-reported','human_listening':'72 clips reviewed by user; single non-blind reviewer; no formal MOS'}
(O/'package_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
