# 声纹核验：运行协议与边界

本轮对所有 7,046 条切片做独立 CAM++ 声纹筛查，不覆盖原始标签。实际完成数量以 summary.json 为准；没有该文件时，运行尚未完整结束。

## 方法

- 模型：3D-Speaker 中文 CAM++，使用 sherpa-onnx 官方发布的 ONNX 权重。
- 运行库只安装到项目 `.local_packages`；权重位于 `models/speaker`。脚本为 `scripts/verify_speakers.py`。
- 每条输入先核对原始 WAV SHA-256，按既有 speech_start/end 裁掉边界，再将 44.1 kHz 重采样至 16 kHz。既有边界尚未经独立 VAD 复核。
- 192 维单位声纹向量按音频与模型哈希缓存。匹配采用余弦相似度，不是身份概率。
- 三个锚点继承元数据中的 user_confirmed 标记：HSK4-1_Q01_U03 / MALE、HSK4-1_Q09_U03 / FEMALE、HSK4-1_Q13_U04 / NARRATOR。本轮未重新人工核验它们。
- 初筛规则：语音不足 2 秒、最高相似度小于 0.60、第一第二名差值小于 0.15、与原有标签不同，任一条件触发 review。阈值为预设启发式，未在本项目真值集校准；provisional_match 仍不等于已确认。
- 独立聚类仅用至少 3 秒且去除完全相同音频的切片，使用平均连接、余弦距离，分别测试 0.30、0.40、0.50。不预设三人，不把聚类个数当作真实人数。

## 产物

- `anchor_matches.csv`：全部音频的最近锚点、分数、差值与复核原因。
- `cluster_sensitivity.csv`：同一批样本在不同阈值的簇编号，编号无身份语义。
- `summary.json`：模型哈希、版本、完整样本计数、筛查统计、聚类敏感性。
- `embeddings/`：可复用计算结果；不属于可直接用于训练的身份标签。
- `cluster_profiles.json`：0.40 距离阈值下的簇规模、原标签构成、试卷分布与中心样本。
- `review.html` / `review_selection.json`：主要簇、严格阈值分裂簇、异常项及随机通过样本的定向复核集；并非全库代表性抽样。
- `review_decisions.csv`：人工身份结论，初始留空；重新生成时保留已有行，只追加新增样本。
- `cross_model_review.csv` / `cross_model_summary.json`：ERes2Net-base 在上述子集上的最近锚点对照。该模型为 3D-Speaker 数据集版本，不是 ERes2NetV2 20 万人版本。跨模型分数不可直接用同一阈值解释。
- `结果报告.md` / `integrity_checks.json`：实测结论及输入输出计数核对。

## 重现

在项目根目录依次执行 `python scripts/verify_speakers.py`、`python scripts/build_speaker_review.py`、`python scripts/crosscheck_speaker_review.py`、`python scripts/report_speaker_verification.py`。依赖版本见 `scripts/requirements-speaker.txt`。Windows 下脚本显式载入项目内的新版 ONNX Runtime，避免系统旧 DLL 抢先载入。全量声纹提取支持按参数 `分片编号 分片数` 分片，全部分片结束后仍需不带参数运行以汇总。

如修改语音边界或预处理逻辑，应另建缓存或归档旧缓存后重新提取；现有缓存仅校验音频与模型哈希，不能自动识别边界元数据变化。不要将汇总阶段读取缓存的耗时当作全量推理耗时。

## 接下来如何形成可训练标签

先核验每个主要簇的中心样本与跨试卷代表，再用第二种声纹架构检查冲突簇；新增说话人使用独立 ID，角色标签另存。抽取高分通过样本作盲审，不能只审失败项。建立同人/异人配对真值后，在开发集校准误接收、误拒绝和拒识阈值，保留独立验证集。短数字/题号不能仅凭孤立声纹硬分配，应结合原长音频上下文。片内换人、重叠语音仍需要说话人分段检测。

本轮没有测量识别准确率，没有证明比人听更准确，也没有将任何切片变更为 training_ready。自动化的直接价值是全量一致筛查、发现跨卷异常、减少需人工精听的范围。

来源：[3D-Speaker 官方仓库](https://github.com/modelscope/3D-Speaker)、[sherpa-onnx 官方声纹模型发布](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)、[官方 Python 调用示例](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speaker-identification.py)。核查日期：2026-11-11。
