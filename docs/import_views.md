# 从 6–12 张普通照片建立场景

这个入口适合把自己拍摄的静态场景变成可供后续检索和编辑的高斯模型。它不读取 COLMAP、已有相机参数、基准场景或人工标签。VGGT 从输入照片估计相机内参、外参、深度和置信度。

## 准备照片

围绕同一组静物平移拍摄，让相邻照片有明显的重叠区域。尽量保持焦距、曝光、拍摄方向和画面比例一致。首张图选清楚且能看到大部分场景的一张。站在原地旋转手机、移动物体、拍摄镜面或透明物体都可能使几何估计失败。

将 6–12 张照片放进一个文件夹。只读取该目录第一层的 JPEG、PNG、WebP 文件，忽略点号开头的隐藏文件，按文件名自然顺序排列。例如 `2.jpg` 排在 `10.jpg` 前。请先把 HEIC 转为 JPEG 或 PNG。

导入时会按 EXIF 方向旋正并转换为 RGB。输出宽度固定为 504 像素，高度按所有照片高宽比的中位数取最近的 14 的倍数，范围为 252–896 像素。各张照片均以中心裁剪适应统一比例，混用横竖图时边缘目标容易被裁掉。原始照片保持不变。

## 直接生成可交互的三维场景

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/stage3_demo.sh desk /path/to/photos "red mug" "book"
```

[完整入口](../scripts/stage3_demo.sh)包括下文的几何建模、区域缓存、16 维身份训练和编辑器导出。打开 `results/stage3/editor/desk/index.html`，将同目录的 `scene.js` 一并保留。拖动旋转，点击选择，改色或隐藏后切换相机。离线版支持命令中列出的短语，点选用屏幕像素的可见高斯特征。所有编辑保留在页面内存里。更换导出词表时重跑命令即可，原有实例权重会沿用。

### 在线自由查询与精细点选

在服务器项目根目录运行以下命令，服务只绑定 127.0.0.1。只需离线版时无需启动此服务。

```bash
ONLINE=1 PORT=8765 CUDA_VISIBLE_DEVICES=0 bash scripts/stage3_demo.sh desk /path/to/photos "red mug" "book"
```

本机另开终端建立转发，SSH 地址使用个人服务器的登录名和主机，端口与实际登录配置一致。随后用浏览器打开 `http://127.0.0.1:18765/`。

```bash
ssh -N -L 127.0.0.1:18765:127.0.0.1:8765 -p 30601 username@host
```

第四阶段的在线精细点选默认启用三维空间约束和其他训练视角的区域支持，复用文本查询的投影缓存。直接启动下方服务时，可追加 `--click-mode dual` 使用第三阶段方法，或 `--click-mode spatial` 只启用距离约束。[方法与对照](final-report.html) · [离线重放夹具与杯子](../results/stage4/editor/clamp/index.html)

精细点选先按预设相机复位，输入点落在原始照片上，由 SAM 生成交互掩码并结合三维实例特征。任意旋转后的视角仍可用默认的本地余弦点选。服务器和 SSH 终端分别按 Ctrl+C 结束。命令会重新导出同名页面，已有训练结果保留。默认以自然排序第一张图为起点，可用环境变量 FIRST 指定从零开始的视角序号。

已有六图演示可直接使用服务器独立项目里的模型，跳过建模。若只需体验，直接打开[已导出的离线版](../results/stage3/editor/toys6/index.html)。

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python src/editor.py toys6 photos --first 1 --out results/stage3/live/toys6 --serve \
  --queries "red toy chair" "green toy chair" "green apple" "red apple" "old camera" "toy elephant" \
  "rubber duck with hat" "rubber duck with buoy" "rubics cube" "pink ice cream"
```

## 仅完成几何建模与区域提取

先按[项目说明](../README.md)准备 Python 环境、VGGT、SAM 2.1 和 CLIP 权重。以下命令在项目根目录执行，`desk` 是场景名，第二个参数换成照片目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/from_images.sh desk "/path/to/photos"
```

该入口依次运行 VGGT、3DGS 拟合、SAM 2.1 和 CLIP 区域缓存。默认保留 60,000 个初始点的预算，优化 1,200 步，随机种子为 0。可用 `--max-points`、`--steps`、`--seed` 调整。场景名可使用中英文、数字、下划线和短横线。

显存紧张时，可给 VGGT 单独启用分块加载和显存分配上限。下例限制的是 VGGT 的 PyTorch 显存分配器，后续拟合和区域缓存进程不继承这个上限。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/from_images.sh desk "/path/to/photos" --offload --max-gpu-gb 4
```

只检查几何时可先运行以下命令，再用上面的完整命令接着拟合。两次应使用相同的输入照片、随机种子和点数预算。

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python src/import_views.py --scene desk --images "/path/to/photos"
```

## 输出与检查

| 路径 | 内容 |
| --- | --- |
| `data/stage3/desk/images/frame_00000.png` 等 | 按导入顺序生成的 RGB 图，可先检查裁剪范围 |
| `data/stage3/desk/cameras.npz` | 每张图的 K 和世界到相机变换 w2c，train 含全部索引，test 为空 |
| `outputs/stage3/desk/vggt6.npz` | 此例为 6 张图。文件名数字随实际张数变化，内含点云、颜色、来源帧、深度、置信度与相机 |
| `outputs/stage3/desk/geometry.json` | 尺度因子、相机两两距离中位数、初始点数、图像尺寸与 VGGT 显存峰值 |
| `outputs/stage3/desk/fit/gaussians.pt` 与 `fit.json` | 高斯参数、相机和训练日志 |
| `outputs/stage3/desk/regions/0.npz` 等 | 对应各视角的 SAM 掩码、质量分与 CLIP 视觉特征 |

VGGT 给出的场景尺度具有任意性。脚本对有效深度和相机平移乘以同一个因子，使有效深度中位数为 1，保持相机旋转和投影关系不变。点云坐标没有米制含义。每帧按深度置信度的第 20 百分位筛选，再均分预算采样，沿像素中心反投影。所有照片都参与建模，因此 `train_psnr` 只能反映拟合程度。这里没有独立测试视角，也不能直接报告语义 IoU。

## 重复运行和恢复

`import.json` 保存原图文件名、SHA-256 和对应阶段的参数。相同命令重复运行会跳过已完整发布的阶段。拟合或区域提取中断时可直接重跑。若输入、训练参数发生变化，或者目标目录中存在无法确认来源的文件，请改用新场景名以保留旧数据。替换模型权重或修改算法后也应换场景名，复用检查不会重新哈希模型权重或自动判断代码变更。

运行以下命令可以在无 GPU 的环境验证 EXIF 旋转、尺度变换、文件保护和缓存复用。测试会模拟 VGGT 和后续训练进程。

```bash
python -m unittest discover -s tests -p 'test_import_views.py' -v
```
