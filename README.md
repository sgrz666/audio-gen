# 语音合成协作仓库 — 代码/配置子集

本仓库保存的是远程服务器 `sg:/data/shangguanrz/projectsss/speakgenerate/wyr~sgrz` 的**代码与文本文件快照**，
不包含模型权重、音频样本和实验数据等大文件。

## 本次上传内容

- 源文件数：3,543
- 总大小：69.7 MB
- 类型：`.py` / `.md` / `.json` / `.txt` / `.sh` / `.yaml` / `.csv` / `.pyi` / `.toml` / `.cfg` / `.ini` / `.h` / `.c` / `.cpp` / `.js` / `.ts` / `.ipynb` / `Dockerfile` / `requirements*.txt`
- 过滤条件：单个文件 < 50 MB，排除 `.git`、`.venv`、`.local_packages` 目录
- 文件清单：见 `FILE_LIST.txt`

| 顶层目录 | 文件数 | 大小 |
| --- | ---: | ---: |
| `audios/` | 128 | 4.9 MB |
| `experiments/` | 1,230 | 11.1 MB |
| `model/` | 187 | 33.8 MB |
| `scripts/` | 267 | 0.8 MB |
| `tools/` | 1,731 | 19.2 MB |

## 未上传的内容

原始目录约 **62 GB / 41,773 个文件**，其中 56 个文件超过 100 MiB（合计约 55 GB，最大单文件 6.2 GB）。
GitHub 会阻止超过 100 MiB 的文件，并建议仓库体积控制在 1 GB 以内、强烈建议不超过 5 GB，
因此模型权重（`.safetensors`/`.bin`/`.pt`/`.pth`）、音频（`.wav`）、实验数组（`.npz`/`.npy`）、
虚拟环境和 Git LFS 对象均未上传。完整大文件清单见 `EXCLUDED_LARGE_FILES.tsv`。

如需这些数据，请直接从源服务器获取，或使用 Git LFS / 对象存储另行托管。

## 备注

- 快照时间：2026-12-02
- 原仓库 `sgrz666/-` 已由账号所有者改名为 `sgrz666/audio-gen`。
