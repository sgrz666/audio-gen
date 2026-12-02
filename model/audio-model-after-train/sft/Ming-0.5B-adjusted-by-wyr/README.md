# 三音色汉语听力考试制卷
本仓库已按项目目录结构直接存放源码与三个固定音色适配权重：权重位于 research/public_hsk/首尾缺字修复/ 下，源码从 app/、external/、scripts/ 等目录开始。SHA256SUMS.txt 可核对权重。
## Windows 本地运行
从 https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5b 或 https://modelscope.cn/models/inclusionAI/Ming-3.0-tts-0.5b 下载完整基座到 models/Ming-3.0-tts-0.5b 。确保 model.safetensors 和 campplus.onnx 是真实模型文件。
在项目根目录执行：
```powershell
py -3.12 -m venv .venv-ming
.venv-ming/Scripts/python -m pip install -r external/Ming-3.0-tts/requirements.txt
.venv-ming/Scripts/python -m pip install numpy scipy av soundfile
.venv-ming/Scripts/python app/ming_segment.py A "请听下面的对话。" output/test.wav
.venv-ming/Scripts/python app/ming_exam_editor.py
```
浏览器打开 http://127.0.0.1:8765/ 。当前单段入口使用 CPU。也可直接打开 app/examples/ming_abc/样卷_听审确认版.html 试听。
## 发布和使用范围
源码、样例音频与适配权重均在本仓库中；*.pt 权重通过 Git LFS 存储，克隆时需安装 Git LFS。代码包含固定音色所需的三段参考录音及合成样例，向同事分发时建议先使用私有仓库。公开发布前确认参考音频及相应音色、适配权重的分发授权。上游实现的条款见 external/Ming-3.0-tts/LICENSE 和 LEGAL.md。
本包用于推理和组卷；训练脚本供参考，原始训练数据未随包分发。
