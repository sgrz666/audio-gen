# 开源汉语听力考试材料调研（2026-11-11）

结论：**有**。官方渠道（汉考国际、台湾华测会、剑桥）公开提供带音频的汉语听力考试样卷/真题，社区有 HSK 分级句子音频数据集；但"可自由再分发的真人考试录音语料库"并不存在，真题音频只能官方页面下载、注意版权。

## A. 官方公开考试听力音频（免费下载，音+文配套，与现有数据最同源）

| 来源 | 内容 | 链接 |
| --- | --- | --- |
| 汉考国际资源中心 | HSK 一至六级真题第一套（各配听力音频文件）、HSK 七—九级样题（听力+口语音频及翻译文件）、新 HSK/YCT 考试大纲听力音频、HSKK 初/中/高级真题（口语引导文件）、BCT(A)/(B) 真题+听力音频 | https://old.chinesetest.cn/godownload.do |
| 中文考试服务网 | 在线模拟考试、样卷下载入口 | https://www.chinesetest.cn/ |
| 台湾华测会 TOCFL 模拟试题 | 五辑听力试题（准备级 Novice、Band A/B/C），每辑含正体/简体试题、在线音档、音档下载、答案、**听力试题文本（转写）**、分数对照表 | https://tocfl.edu.tw/tocfl/index.php/teach/test/page/1 |
| CCCC 儿童华语文能力测验 | 三等级听力/阅读题型库在线练习 | https://tocfl.edu.tw/tocfl/index.php/test/cccc/list/7 |
| Cambridge IGCSE Mandarin (0547) | specimen/past papers，2022 Specimen Paper 1 Audio（MP3 29MB）可公开下载；面向外语学习者，水平偏初级 | https://www.cambridgeinternational.org/programmes-and-qualifications/cambridge-igcse-chinese-mandarin-foreign-language-0547/past-papers |

注意：TOCFL 为台湾规范（繁体、台湾普通话腔调），入模前需评估与目标音色的差异；剑桥为"汉语作为外语"初级口径。

## B. 社区开源数据集

| 数据集 | 规模与内容 | 许可 | 链接 |
| --- | --- | --- | --- |
| no7z/hsk-sentences-audio | 4,354 句按 HSK 3.0 官方词表分级（1-6 级零超纲词）、8,708 个 MP3（常速+慢速）、拼音/分词/语法点标签 | 数据 CC-BY-SA 4.0，代码 MIT | https://huggingface.co/datasets/no7z/hsk-sentences-audio （GitHub: https://github.com/no7z/hsk-sentences-audio ） |
| hugolpz/audio-cmn | 中文词条开源音频（词级，适合做读音辅助检查素材） | 开放数据 | https://github.com/hugolpz/audio-cmn |

**重要标注**：hsk-sentences-audio 的音频是 CosyVoice2-0.5B 本地合成（Apache-2.0），不是真人录音。可用于文本对照、评价素材、合成侧实验，**不可作为"真人播音"克隆/微调数据**，避免数据污染与自我循环。

## C. 相邻开源语料（非考试，可支撑任务书各项能力，均为研究用途许可）

| 语料 | 用途 | 链接 |
| --- | --- | --- |
| WenetSpeech（SLR121，10,000+小时多域中文，含朗读/播报/口语域标注） | 播报风格泛化、语速/节奏统计 | https://www.openslr.org/121/ ；https://github.com/wenet-e2e/WenetSpeech |
| MagicData 朗读语料（SLR68，755h、1080 人、转写准确率>98%） | 多说话人朗读适配、说话人泛化 | https://www.openslr.org/68/ |
| MagicData 对话语料（SLR123，180h 对话、丰富标注） | 对话轮次、语气研究 | https://www.openslr.org/123/ |
| AISHELL-3（SLR93，218 人 TTS 级语料，带韵律标注） | 韵律/停顿控制参考 | https://www.openslr.org/93/ |
| Primewords（SLR47，100h）/ ST-CMDS（SLR38，855 人）/ THCHS-30（SLR18）/ AISHELL-1（SLR33）/ CN-Celeb（SLR82） | 补充说话人与录音风格多样性 | https://www.openslr.org/47/ ；https://www.openslr.org/38/ ；https://www.openslr.org/18/ ；https://www.openslr.org/33/ ；https://www.openslr.org/82/ |
| ESD 情感语料（中/英各 10 人，平静·高兴·生气·悲伤+中性，与任务书四情绪一致） | 情绪控制实验补充 | https://github.com/HLTSingapore/Emotional-Speech-Data |
| M3ED（中文多场景多情绪 9 人） | 情绪控制补充 | https://github.com/Tzhysz/M3ED |

统一索引：OpenSLR 资源列表 https://www.openslr.org/resources.php

## D. 版权与使用边界

- 汉考国际真题/样卷音频版权归汉考国际，官方页面公开提供自测用途；项目内部训练、论文报告来源可用，**再分发衍生音频或商用需授权**。
- TOCFL 模拟试题官方免费提供下载学习使用，衍生使用同样需遵守其页面说明。
- 剑桥 specimen 公开；完整 past paper 音频需 School Support Hub 账号。
- 商业站（DigMandarin、That's Mandarin 等）只是官方样卷的转载聚合，不宜作为数据来源引用。
