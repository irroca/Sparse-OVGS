# 稀疏视角三维实例选择与编辑 · 迁移与复验

2026 年 12 月 14 日归档。权重来自原实验持久卷。恢复时没有重新训练。[历史 README 与核验程序](provenance/stage4/)保留原始版本。克隆后可直接按[快速复现指南](README.md#克隆后复现)运行。

## 换机后先验证

Git、Python 3.11 或更高版本即可。若已在克隆目录内，从第三条命令开始。独立 bundle 含实际模型二进制文件，可断网使用。

```bash
git clone sparse-ovgs-repro.bundle sparse-ovgs
cd sparse-ovgs
python3 scripts/verify_archive.py --tables
```

校验程序读取 [归档清单](provenance/experiment.sha256) 中的 1,712 个原实验文件，对照 SHA-256，检查压缩容器和训练记录，并在临时目录删除后重建第二至四阶段的 32 张汇总表。安装 NumPy、Pillow 和 OpenCV 后可改用 `--all-tables`，连同第一阶段共 34 张。复算使用既有逐项结果，不运行 GPU 推理。第四阶段应读到 70,560 行，1,824 个第三阶段配对值的最大误差为 0，锁定测试集投影 IoU 为 53.3410%。

可直接打开 [总报告](docs/final-report.html)、[夹具与杯子对照](results/stage4/editor/clamp/index.html) 或 [六图场景编辑器](results/stage3/editor/toys6/index.html)。演示引用的少量画面和已渲染案例随成果保存。

## 归档内容

| 内容 | 保留理由 |
| --- | --- |
| 42 份正式 3DGS 场景权重、104 份正式实例特征权重 | [训练索引](provenance/checkpoint-paths.csv) 逐项关联路径和训练记录，包含主方法、种子与消融 |
| 另 1 份场景和 1 份实例特征 | 六图流程的独立复核运行 `toys6_verify`，不计入 146 份正式模型 |
| 23 份随机对照、38 份冻结点击证据 | 保留原始对照与预测输入，支持重建第四阶段得分 |
| 144 份区域文件、六图导入参数与几何 | 保留训练时的分区、相机、点云和坐标系，方便复用既有场景 |
| 代码、配置、依赖锁、训练日志、逐项结果、协议、报告和离线演示 | 支持独立分析和结果追溯 |

[张量索引](provenance/tensors.jsonl) 共 209 个 PyTorch 文件。恢复时在服务器上用 PyTorch 检查张量及有限性，本地按原卷哈希比对。另有 [16 份第四阶段历史哈希](provenance/original-stage4-models.sha256) 可交叉验证，其余模型的哈希来自恢复时读取的持久卷。[四阶段历史索引](provenance/deliveries.csv) 中旧版文件保存在 [历史版本包](provenance/prior-versions.zip)。离线校验对其中的公开输入仅核对已登记摘要，实际文件在下方数据准备时验证。

未打包公开数据集、基础模型、外部仓库、Python 环境、下载分片及普通预测或深度缓存。训练脚本会写入对应目录，开展新实验请使用独立克隆和新的场景名，保留一份未改动的归档。旧脚本可能依赖中间缓存，不宜直接在原归档上执行全套训练。

## 按需获取公开资源

在项目根目录操作。数据准备仅需 Python 3.12、curl、NumPy、SciPy 和 Pillow，使用训练时的版本可降低平台差异。下方各组可组合，已有文件会先校验。脚本不启动训练，不覆盖配置、历史表或已有的不同内容。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 scipy==1.18.1 pillow==13.0.0
python scripts/fetch_public.py lerf ycb
python scripts/verify_stage4.py
```

| 命令参数 | 处理内容 |
| --- | --- |
| `lerf` | 从固定版本 ZIP 准备 LERF-OVS 四个场景及第二组划分，提取六张示例照片并转换为 toys6 输入 |
| `test` | 只准备最终测试的 52、53 号场景，约 129 MB |
| `sam` | 只准备 SAM 2.1 Tiny 及对应源码 |
| `ycb` | 从固定版本 YCB-V 的指定字节范围重建 48–53 号场景，复核四份点击配置 |
| `models` | SAM 2.1 Tiny、CLIP ViT-B/16 和分词器等，逐项核对原始 SHA-256 |
| `vggt` | 按需分块下载并校验 VGGT-1B，约 5 GB |
| `code` | 用 Git 检出固定提交的 SAM 2 和 VGGT |
| `all` | 执行上述全部步骤，可追加 `--offline` 仅使用本机已有来源 |

原始数据下载地址和哈希分别保存在脚本、[校验表](checksums.sha256)、[VGGT 哈希](logs/sha256.txt) 和 YCB-V 转换程序里。同时指定 lerf 和 ycb 时，程序在临时目录生成 288 个公开衍生文件，首先核对[文件哈希](provenance/public-derived.sha256)。对于不同平台生成的 PNG 与 LERF 相机文件，若字节不同，再比对[解码后的 RGB 与相机数组](provenance/public-content.sha256)。相机浮点数按 10 位小数归一，图像逐像素核对。YCB-V 图片还核对尺寸和颜色模式，其余 YCB-V 输入保持原始字节校验。若上游内容变更，校验会失败。

## 从权重重建预测

最终测试使用 `python scripts/reproduce_test.py`，按需下载公开输入并直接完成渲染和对照。以下命令适用于另行导出所有场景的得分。

完整 GPU 环境以 Linux x86-64、Python 3.12 和 CUDA 13.0 为基准，见 [原环境](provenance/platform.txt) 和 [依赖](requirements.lock)。仅恢复第四阶段得分需要 CUDA 版 PyTorch，无需下载图像、SAM、CLIP 或 VGGT。若已建好同版本环境，可跳过安装。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python scripts/replay_scores.py --write cache/rebuilt-scores
```

保存到新的空路径。脚本按原方法读取 38 份点击证据和对应的三组实例特征，重建 114 份预测。原服务器上对照原始得分缓存时，1,140 个张量全部逐元素相同，见[对比记录](provenance/score-comparison.log)。跨硬件或软件版本的浮点结果可能有差异。

## 再次迁移

```bash
python3 scripts/create_bundle.py ../my-sparse-ovgs.bundle
```

打包器只选择归档清单与恢复工具，在临时 Git 仓库中建立快照，保留原来的忽略规则。它不会推送到远端，也不包含后来新增的实验。普通新建仓库的 `git add .` 会忽略 `outputs/` 和 `*.pt`，请用此打包器或从已经包含模型的归档克隆。原 bundle 的提交仅用于传递恢复快照。
