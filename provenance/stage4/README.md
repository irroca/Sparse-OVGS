# 稀疏视角下的开放词汇 3D Gaussian Splatting

## 最终交付 · 稀疏视角下的三维实例选择与编辑

[阅读完整实验报告](docs/final-report.html) · [下载离线演示包](results/stage4/sparse-ovgs-demo.zip) · [PDF 版](docs/final-report.pdf) · [Markdown 原文](docs/final-report.md) · [前三阶段技术附录](docs/stage1-3-review.html)

[操作夹具和杯子的三维方法对照](results/stage4/editor/clamp/index.html) · [六张原图生成的三维编辑器](results/stage3/editor/toys6/index.html) · [从自己的照片开始](docs/import_views.md)

用户在一张图中点中夹具，换个角度，为什么墙面也被选中？第四阶段定位到低可见度高斯的错误先验传播，加入按三维前景范围确定的距离权重，再用其他训练相机中的自动区域支持补回目标。在线精细点选默认采用该版本。离线对照重放两次预计算的 SAM 提示，也能本地点选、转动、改色、隐藏和撤销。

| YCB-V 单次点选，留出帧编辑投影 IoU | 直接反投影 | 第三阶段实例模型 | 空间约束与共视 |
|---|---:|---:|---:|
| 48、49 开发 | 50.44% | 52.66% | 55.39% |
| 50、51 验证与选型 | 49.60% | 50.83% | 52.10% |
| 52、53 锁定后测试 | 47.66% | 49.66% | **53.34%** |

最终测试的 36 个模拟正点中，相对旧模型 34 次改善、1 次持平、1 次下降。标注外误选像素平均减少 52.50%，其他已标注物体上的误选略增。固定阈值下，不训练实例特征的强对照也达到 52.76%。按直接反投影的选择数量重排时，零先验对照更强。相关限制、反例和复现命令见总报告第 8 至 12 节。所有定量分数都是已标定相机下的二维投影指标。

[第四阶段协议](docs/stage4-protocol.md) · [选型后测试规则](docs/stage4-test-protocol.md) · [汇总](results/stage4/summary.csv) · [逐提示](results/stage4/by_prompt.csv) · [核心算法](src/support.py) · [重跑评测](scripts/stage4.sh)

```bash
# 本地复算和检查第四阶段，Python 标准库即可
python3 scripts/verify_stage4.py
python3 src/stage4_report.py
python3 scripts/stage4_figure.py
```

快照核验请在重新训练前执行。第四阶段更新了项目说明、导入文档、在线服务和浏览器测试。[第三阶段原版四个文件](results/stage4/stage3-originals.zip)已归档，核验程序会在内存中读取它们并比对原清单，不会覆盖现行代码。离线演示包请先解压，可直接打开 comparison/index.html 和 toys6/index.html。

## 项目终点 · 视觉多模态算法实习

**给定 6–12 张照片，怎样稳定选中一个三维物体，换个角度编辑时又不误改相似的邻物？** 先量化投票和候选错误，再通过可微渲染学习每个高斯的实例特征。纯文本与一次用户确认各自评测。项目交付包括从原图到交互编辑的管线、可训练模型和对比损失、相机与梯度验证、跨数据集评测、耗时与显存分析。

[第三阶段实验协议和验收条件](docs/stage3-protocol.md) · [从个人照片重建](docs/import_views.md)

## 第三阶段 · 从选择到实例编辑

[打开三维编辑器](results/stage3/editor/toys6/index.html) · [主实验与失败分析](docs/stage3-results.md) · [模型和梯度](src/instance.py) · [外部数据集](docs/stage3-dataset.md) · [逐实例指标](results/stage3/by_object.csv) · [训练记录](results/stage3/training.csv)

6 张原始 JPG 已跑通预测相机、3DGS、SAM 2.1、CLIP、实例训练和 WebGL 编辑。在已标定的 YCB-Video 两个场景，固定同一个 SAM 单点掩码，加入学习到的高斯特征后，全部 54 次点提示的跨视角编辑投影 IoU 从 50.44% 提高到 52.66%。两把夹具均下降。纯文本仍采用 soft3，精细点选是可选的交互纠偏方式。全部指标针对留出图上的投影。

![六视角原图建模的三维编辑器](results/stage3/editor/preview.png)

在已有环境从个人照片开始，或只在本地从已经同步的记录重算报告。

```bash
# 服务器，替换为实际照片目录和英文短语
CUDA_VISIBLE_DEVICES=0 bash scripts/stage3_demo.sh desk /path/to/photos "red mug" "book"
# 本地，标准库即可
python3 src/stage3_report.py
```

## 第一阶段 · 视角和投票

**核心问题是固定几何之后，为什么增加语义视角有时会让目标消失？** 本项目以 LERF-OVS 为起点，用相同的训练帧分别建立传统多视角立体和 VGGT 深度初始化，再冻结高斯，测量语义证据数量、投票方式和分割阈值的影响。

[实验报告](docs/results.md) · [本地案例对照](results/index.html) · [相关工作与下一阶段计划](docs/research.md) · [首轮实验协议](docs/protocol.md) · [逐配置结果](results/all.csv) · [三种训练顺序汇总](results/macro.csv)

## 第二阶段 · 候选重排与训练视角复验

[完整报告](docs/stage2-results.md) · [查看全部 208 个图词对与 7 帧改色](results/stage2/index.html) · [主实验协议](docs/stage2-protocol.md) · [跨相机复验](results/stage2/transfer.csv) · [等面积检验](results/stage2/area_summary.csv) · [SparseLGS 核查](docs/stage2-baseline.md)

固定 12 张训练图、三种优化顺序、0.5 阈值，加入留一视角共视重排与加权后，二维 mIoU 从 31.36% 提高到 34.72%。在种子 0 上做等面积检验，原 12 张的 3.45 点增益中有 3.32 点来自预测面积变化。简单的前三候选软融合用相对阈值可达 38.31%。这些结果来自同一批四场景，不足以证明三维身份识别改善。

在首轮完整缓存就绪后执行以下命令。脚本复用首轮模型，仅在独立的第二阶段目录中生成新相机、特征、模型和统计。两个报告脚本也可在本地直接读取已同步的 CSV，使用 Python 3.10 以上的标准库即可。

```bash
# 在远程项目根目录选择一张可用卡，串行复现第二阶段
bash scripts/stage2.sh 0
# 仅从已有记录重算统计
python3 src/subset_report.py
python3 src/stage2_report.py
```

阶段二数据在服务器的 `data/stage2/`、`outputs/stage2/`、`results/stage2/`、`logs/stage2/`。实际实验按场景并行，脚本提供单卡等价入口。更改算法、种子或切分时应使用新目录，避免旧文件被复用或覆盖。单独运行 `src/edit.py` 可选 `--method joint`，以相同模型和区域执行候选重排与改色。省略该参数沿用首轮置信度方案。

## 前两阶段的范围

已知标定的 6 / 12 视角重建、SAM 2.1 区域生成、CLIP 文本检索、可见性融合、置信度对照、留出视角渲染、逐高斯改色与隐藏。所有评测都是图像级。前两阶段尚未实现同类实例身份学习、空间指令解析、遮挡补洞或独立的三维实例评测。当前是自建诊断基线，不能声称复现了 SparseLGS 官方成绩。

本地目录保存代码、协议、逐查询结果和案例。服务器目录为 `/workspace/sparse-ovgs-20261212`，其中 `outputs/` 还保留模型、点云、深度、预测图与训练日志。服务器原有项目、数据和 Python 环境均未作为实验输入。

## 复现

在项目根目录执行。已验证环境为 Linux x86_64、Python 3.12、CUDA Toolkit 13.0、NVIDIA L40、PyTorch 2.9.1+cu130 和 gsplat 1.5.3。首次编译需要 nvcc 和 g++。环境激活脚本把缓存留在项目目录内。已部署服务器可以直接从第二步开始。

### 1. 从空目录部署

```bash
# 默认下载源为 Hugging Face，必要时可将 HF_ENDPOINT 设置为可访问的镜像。
bash scripts/setup.sh
python3.12 scripts/download_vggt.py
```

依赖和模型版本见 `requirements.lock`、`checksums.sha256`、`scripts/setup.sh`。VGGT 单独校验后才会发布到 weights/vggt.pt。初次实验分步安装，setup.sh 汇总相同版本和命令，尚未在第二台空白服务器完整重装。

### 2. 最小实验

```bash
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
python -m unittest discover -s tests -v
python src/smoke.py
python src/prepare.py --scenes teatime
python src/regions.py --scene data/prepared/teatime --views 12 --out outputs/teatime/regions
bash scripts/run.sh teatime stereo 12
bash scripts/run.sh teatime vggt 6
```

`scripts/run.sh` 的参数依次是场景、几何方法、图像数、优化种子和深度正则权重，后两项默认为 0。初始化缓存按场景、方法和视角数命名。改变分辨率、标定、切分或初始化参数时，请使用独立的输出目录或重新生成对应的几何与区域缓存。重跑相同参数会覆盖该配置的结果。

### 3. 完整实验

```bash
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
python src/prepare.py
for s in teatime ramen figurines waldo_kitchen; do
  python src/regions.py --scene data/prepared/$s --views 12 --out outputs/$s/regions
  for seed in 0 1 2; do bash scripts/run.sh "$s" stereo 12 "$seed"; done
  if [[ $s != waldo_kitchen ]]; then bash scripts/run.sh "$s" stereo 6; fi
  python src/shuffle.py --scene data/prepared/$s --run outputs/$s/stereo12_s0_d0 --regions outputs/$s/regions
done
# 该场景六视角的传统几何未通过匹配检查，单独运行可重现报错。
# bash scripts/run.sh waldo_kitchen stereo 6
bash scripts/vggt_batch.sh 0
for s in teatime ramen figurines waldo_kitchen; do
  python src/shuffle.py --scene data/prepared/$s --run outputs/$s/vggt12_s0_d0 --regions outputs/$s/regions
done
python src/diagnose.py
```

`scripts/vggt_batch.sh` 在指定物理卡上串行运行，已完成的配置会跳过。显存紧张可在 `src/vggt_geometry.py` 添加 `--offload --max-gpu-gb 4`，模型块逐层进出显存。批处理的可用显存检查属于本次共享服务器的运行设置。

### 4. 文本改色和结果页

```bash
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
for q in apple 'bag of cookies'; do
  python src/edit.py --scene data/prepared/teatime --run outputs/teatime/stereo12_s0_d0 \
    --regions outputs/teatime/regions --query "$q" --out "results/edits/${q// /_}"
done
python src/report.py
```

在本地打开 `results/index.html`，无需联网。CLI 支持自定义英文短语、`--color 220 35 45` 和 `--action hide`。每次先选出固定的高斯集合，再在所有留出相机中渲染，原始场景检查点保持不变。改色阈值作用于高斯，评测阈值作用于渲染后的像素，二者的掩码不完全相同。

## 结果文件

- `results/<scene>/split.json` 记录按顺序选出的训练帧和独立评测帧。6 张是 12 张的前缀。
- `results/<scene>/<配置>/` 中的 fit.json、views.csv、metrics.csv 和 evidence.csv 分别提供优化日志、留出帧 PSNR、每个查询的 IoU 与原始投票证据。shuffle.csv 中 -2、-1 分别代表基线和原配权重，0 至 31 代表随机排列。
- `results/<scene>/diagnostic_2d.csv` 属于独立的事后分析，读取测试图和标注。训练与高斯预测从不访问此输出。
- `src/report.py` 导出案例和 CSV，`results/cases/` 叠加图底图使用真实留出图，`results/edits/` 展示从高斯重新渲染的结果。
