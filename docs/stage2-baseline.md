# SparseLGS 强基线核查

2026 年 12 月 13 日。**已核对官方源码、公开资源、实际抽帧和评测输入，未运行第三方代码，未得到 SparseLGS 的实测分数。** 即使补齐权重，直接对当前 LERF-OVS 完整图像目录执行官方四视角默认抽样，四个场景都没有可供快速评测的标注帧。下面将这个可复查的事实与论文使用的具体划分分开。

## 1. 先核对数据，避免空跑

核对的代码为 [SparseLGS 提交 7ecbe07](https://github.com/hu997372/sparselgs-code/tree/7ecbe07eba28063101510cecf535f458c9f57713)，数据为 [LERF-OVS 固定版本](https://huggingface.co/datasets/MinghanQin/lerf_ovs/tree/dd6993bbbbc75140ca4ff7751466f132b1fb916b)。下载了官方源码归档并比对 Git 树，665 个文件的 Git blob 哈希全部匹配。仅分段读取数据 ZIP 的目录与标注所在区间，检查 22 份 JSON 的 CRC、`info.name` 和文件名，确认与首轮留出集合一致。

[MASt3R 初始化代码](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/coarse_init_mast3r_eval.py#L34-L75)默认 `llffhold=0`。空工作目录下，它将图像文件名排序，在首尾间均匀选取四个索引并向下取整。部分场景帧号不连续。官方[快速评测](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/eval/evaluate_iou_loc_fast.py#L235-L280)只取稀疏输入图像与标注帧的交集，交集为空时会抛出 `No rendered train frames overlap labels`。以下帧号省略前缀和前导零。

| 场景 | 图像数 | 默认抽取四帧 | 人工标注帧 | 交集数 |
|---|---:|---|---|---:|
| teatime | 177 | 1、59、118、180 | 2、25、43、107、129、140 | 0 |
| ramen | 131 | 1、44、87、131 | 6、24、60、65、81、119、128 | 0 |
| figurines | 299 | 1、100、199、301 | 41、105、152、195 | 0 |
| waldo_kitchen | 187 | 1、63、125、190 | 53、66、89、140、154 | 0 |

下面的脚本使用项目已下载的原始 ZIP，仅依赖标准库，能重算上述交集。使用另一个数据版本或预置四张图片时应重新检查。

```bash
python - <<'PY'
import json
from pathlib import Path
from zipfile import ZipFile
with ZipFile('data/lerf_ovs.zip') as z:
    for scene in ('teatime', 'ramen', 'figurines', 'waldo_kitchen'):
        paths = z.namelist()
        frames = sorted(Path(p).stem for p in paths
                        if p.startswith(f'lerf_ovs/{scene}/images/')
                        and Path(p).suffix.lower() in {'.jpg', '.jpeg', '.png'})
        labels = {}
        for p in paths:
            if p.startswith(f'lerf_ovs/label/{scene}/frame_') and p.endswith('.json'):
                data = json.loads(z.read(p))
                stem = Path(data['info']['name']).stem
                assert stem == Path(p).stem
                labels[stem] = len({o['category'] for o in data['objects']})
        picked = [frames[j * (len(frames) - 1) // 3] for j in range(4)]
        print(scene, len(frames), picked, sorted(labels), sorted(set(picked) & labels.keys()))
PY
```

[论文表 V 和表 VIII](https://arxiv.org/html/2412.02245v3)分别使用 Teatime 四视角完整评测和 2、4、6 视角共享的评测子集。公开材料中未查到精确输入帧和评分清单。[作者仓库问题 #1](https://github.com/hu997372/sparselgs-code/issues/1)也询问了该划分和测试相机，当次核查未见回复。

还可用评分分母交叉核查。在表 V 的四帧恰好均有标注、采用当前代码按图词对计数并四舍五入至四位小数的假设下，六帧分别有 11、11、10、11、7、9 个去重类别。枚举 15 种组合，同时符合论文 LocAcc 0.8684 和 0.8947 的有三组，均含 129、140 及 2、25、107 中的任意两帧。两项数值分别对应 33/38 和 34/38。**分母无法唯一确定输入划分。** 不应按复跑得分最接近论文来选帧。

## 2. 快速评测还缺什么

[项目页](https://ustc3dv.github.io/SparseLGS/)、[官方说明](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/README.md#L42-L101)、[GitHub Releases](https://github.com/hu997372/sparselgs-code/releases)、[Hugging Face 模型](https://huggingface.co/models?search=sparselgs)和[数据集](https://huggingface.co/datasets?search=sparselgs)中均未找到可直接使用的场景模型、成对码本或压缩渲染包。上述搜索范围外可能另有资源。仓库提供训练和评测源码，通用基础模型的权重可从上游取得。

| 快速评测输入 | 匹配条件 |
|---|---|
| `data/teatime/dust3r_4_views/images/` | 恰好四个输入帧名。程序将文件名排序后与数字顺序的渲染一一对应。 |
| `language_features/<stem>_f.npy` 和 `language_features_dim3/<stem>_f.npy` | 位于上述场景的 `dust3r_4_views/` 下。每个被评测帧都需要同一运行产生的 K×512 和 K×3 对应表，行序一致。 |
| `output/teatime/4_views_<level>/train/ours_1000/renders_npy/*.npy` | 每个特征层都要有四份 H×W×3 渲染，分辨率须与原标注一致。Teatime 为 730×988。 |
| `lerf_ovs/label/teatime/frame_*.json` | 作者按 `info.name` 对齐图像，读取类别词、框和多边形。 |
| [OpenCLIP ViT-B-16](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/tree/main) | [官方文本编码器](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/utils/openclip_encoder.py#L16-L64)指定 `laion2b_s34b_b88k`，safetensors 文件为 598,516,980 字节。首轮使用的 OpenAI 权重虽同为 512 维，特征空间不同。 |

若取得上述输入，评测无须重新训练高斯或编译光栅化器。需要 PyTorch、torchvision、OpenCLIP、NumPy、OpenCV 和 tqdm。仅有场景检查点仍需补齐码本并渲染。完整重训另需 MASt3R、SAM ViT-H、[RoMa Indoor 和 DINOv2](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/RoMa-main/romatch/models/model_zoo/__init__.py) 等上游模型。官方记录的 Linux、Python 3.10、PyTorch 2.1.0、CUDA 12.1 和 NumPy 1.26.4 环境应单独构建，避免改动当前工程环境。

## 3. 可执行性验证安排

目标是先完成**自定四帧、同视角评测**。这是单独的实验，不能用于选取本项目留出视角的超参。以下是静态核查后的命令示例，尚未实际执行。

1. 在独立目录检出上述提交，根据[官方安装说明](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/README.md#L19-L74)部署环境、子项目和模型。准备解压的 LERF-OVS。以下命令均在该检出的仓库根目录运行，`LERF_ROOT` 指向包含 `label/` 和 `teatime/` 的绝对路径。
2. 若以后获得作者的精确帧号，优先另建目录按作者帧号运行。当前的预检用例只按排序后的标注帧列表均匀抽四张，不读类别或掩码参与训练。Teatime 得到 2、25、107、140 共 42 个图词对。初始化器发现已存在四张图时会直接使用它们。
3. 取得作者预计算结果后，可跳过训练，按对应帧清单直接运行最后一条命令。记录实际模型版本、训练帧、渲染顺序和检查点，禁止复用首轮缩放后的图像或不同运行的码本。

```bash
set -eu
: "${LERF_ROOT:?Set LERF_ROOT to the extracted lerf_ovs directory}"
mkdir -p data/teatime
ln -s "$LERF_ROOT/teatime/images" data/teatime/images
mkdir -p data/teatime/dust3r_4_views
mkdir data/teatime/dust3r_4_views/images
for id in 00002 00025 00107 00140; do
    cp "$LERF_ROOT/teatime/images/frame_${id}.jpg" data/teatime/dust3r_4_views/images/
done
DATASET=teatime N_VIEWS=4 INITIALIZER=mast3r ITER=1000 \
RUN_GEOMETRY_INIT=1 RUN_RGB_TRAIN=1 RUN_SAM_CLIP=1 RUN_AUTOENCODER=1 \
RUN_LANG_FUSION=1 RUN_FEATURE_TRAIN=1 RUN_RENDER=1 \
FEATURE_LEVELS="1 2 3" bash new_ins_train.sh

python eval/evaluate_iou_loc_fast.py \
    --dataset_name teatime --source_path data/teatime/dust3r_4_views \
    --json_folder "$LERF_ROOT/label" --feat_dir output/teatime \
    --output_dir eval_result/custom4 --n_views 4 --total_iters 1000 \
    --feature_levels 1,2,3 --mask_thresh 0.6
```

[训练脚本](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/new_ins_train.sh#L235-L238)按空白拆分 `FEATURE_LEVELS`，未显式指定 `LANG_FUSION_LEVELS` 时只对第一个层级做融合。上述示例保留了作者 README 训练命令的行为，实际日志应核查 `Language fusion levels`。如要让三层均参与融合，显式指定 `LANG_FUSION_LEVELS="1 2 3"` 并记为另一配置。

[评测参数解析](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/eval/evaluate_iou_loc_fast.py#L215-L225)与 README 的示例有两处不一致。多个层级须用逗号分隔，传入空格串会触发整数转换错误。程序会在 `--json_folder` 后自动追加场景名。运行后检查 `eval_result/custom4/teatime_4views_semantic.json` 的 `eval_stems`、`num_images=4`、`num_prompts=42`、`feature_levels=[1,2,3]`。重复执行会覆盖同名 JSON，另存各次结果。

## 4. 与本项目的可比性

- [官方实现](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/eval/evaluate_iou_loc_fast.py#L103-L212)以三维紧凑编码和该输入帧的码本做最大点积匹配，恢复 512 维特征。每个正词与四个固定负词分别计算二分类概率，取最低正类概率。后续包含 30×30 平滑、逐图归一化、截断变换、0.6 阈值和 7×7 多数滤波。这个 0.6 无法直接套用到首轮的可见性投票概率上。
- [真值处理](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/eval/evaluate_iou_loc_fast.py#L57-L86)将同名目标合并。官方 mIoU 是图词对 IoU 的均值，`iou2` 为总交集除以真值总面积，即像素召回率。定位接受任一并列峰值落入任一目标框，常数图也可能命中。[本项目](../src/metrics.py)只取单个峰值并拒绝近常数图。两者都不能凭这一指标证明实例身份保持。
- 本项目训练图与标注留出图互斥。即使把官方路径中的 `train` 改成 `test`，仍缺少每个新视角的对应码本。直接用测试 RGB 生成码本会改变输入条件。官方脚本可选的 [init_test_pose.py 调用](https://github.com/hu997372/sparselgs-code/blob/7ecbe07eba28063101510cecf535f458c9f57713/new_ins_train.sh#L465-L471)在本次代码树里也没有对应文件，默认同视角评测不依赖它。
- 公平比较可分两张表。第一张按自定四帧输入分别跑官方实现与本项目，使用相同图像分辨率、查询集和评分代码。第二张沿用[留出协议](protocol.md)，在相同相机、分辨率和输入预算下比较。如把 SparseLGS 改成训练帧共享码本、仅从训练相机求坐标对齐，单列为改编版本。禁止用测试图特征、测试掩码或按测试真值挑选语义层级。
