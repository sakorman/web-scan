# M5 上 1024 长边融合损失的训练对照

1024 精细档继续使用 Brush 原版 RGB 损失。融合计算在六组配对中都更快，但两个实际达到 1024 长边的场景都超过了预设的留出画质容差。此前通过验收的 512 长边档采用较少的步数和高斯预算。[512 档实现与实测](BRUSH-FUSED-LOSS.md)

## 实拍结果

2026-12-07，同一台 Apple M5 以 Metal 串行训练，每份模型从同一场景的稀疏点重新开始。每个场景使用种子 42、43 各做一对实验，下表取两次均值。运行前约定两个种子都要提速，同时每个场景的平均 PSNR 下降不超过 0.2 dB，平均 SSIM 下降不超过 0.005。[逐次数据、输入摘要与预设标准](benchmarks/brush-fused-1024.json)

| 场景与实际画幅 | 定位 / 输入 | 训练 / 留出 | 原版 → 融合（秒） | 加速比 | 留出 PSNR（dB） | 留出 SSIM | 验收 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ETH3D pipes · 1024×682 | 14/14 | 12/2 | 208.19 → 96.32 | 2.16× | 19.543 → 18.861 | 0.81917 → 0.81379 | PSNR、SSIM 超限 |
| ETH3D office · 1024×683 | 26/26 | 22/4 | 204.95 → 97.07 | 2.11× | 21.442 → 21.528 | 0.91157 → 0.90325 | SSIM 超限 |
| TUM desk · 640×480 | 97/97 | 84/13 | 134.38 → 104.69 | 1.28× | 24.690 → 24.559 | 0.84185 → 0.84038 | 通过 |

两组 ETH3D 复用共享 RADIAL 内参的 SfM 和去畸变照片。desk 复用纯 RGB 自研位姿及固定针孔内参，原图长边 640，训练保留原尺寸。每组均无定位失败。所有照片参与上游求姿，按文件名排序后从首张起每八张留出一张，留出照片不参与高斯训练。输入、稀疏模型、每张留出照片与评分尺寸在配对内一致。[位姿与采样](TUM-DENSE-RGB.md)

每条损失路径先预热 10 步。种子 42 先测原版，43 先测融合。每次启动新的 Brush 进程，计时从启动到退出，包含读取照片、6,000 步训练、留出评估与 PLY 导出。SfM 直接复用。从上传到客户端下载的完整耗时未测。浏览器在训练结束后打开。

| 场景 | 进程峰值 footprint（MiB，原版 → 融合） | 峰值 RSS（MiB） | 实际高斯数范围（原版 / 融合） | SH3 PLY 大小范围（MiB，原版 / 融合） |
| --- | ---: | ---: | ---: | ---: |
| pipes | 1490 → 1303 | 682 → 721 | 76,762–78,221 / 74,948–75,196 | 17.28–17.61 / 16.87–16.93 |
| office | 1495 → 1373 | 713 → 721 | 75,340–75,933 / 75,236–76,726 | 16.96–17.09 / 16.93–17.27 |
| desk | 1510 → 1424 | 589 → 475 | 150,000 / 150,000 | 33.76 / 33.76 |

内存取自 macOS `/usr/bin/time -l` 的整个进程峰值，是两个种子的均值。三组的进程内存占用峰值均下降，pipes、office 的 RSS 小幅上升，GPU 专用内存未单独测量。每份最终 PLY 已核对 45 个高阶 SH 系数及实际字节数。

## 留出照片与漫游

种子 42 的同机位对照从左到右为原片、原版和融合。pipes 第 8 张中，融合模型的弯管边缘比原版清楚。换到第 0 张，融合版的逐图 PSNR 低 1.81 dB。office 第 16 张在种子 42 下低 0.65 dB，在种子 43 下高 1.25 dB。逐图 PSNR 使用导出的 8 位 RGB 和双线性缩放的原片复算，验收表使用 Brush 原生评分。

![同一留出机位的原片与两份模型](screenshots/fused-1024-camera.jpg)

六份种子 42 模型从各自相同的拍摄机位向右拖动 45 像素、向上拖动 6 像素。pipes 管壁周围两版都有重影，office 的融合版在白板右上方可见一道竖向亮带，desk 的两份模型都难以读清键帽。此次短距离转向不足以统计整个场景的空洞或漂浮物。

![相同拖动后的原版与融合模型](screenshots/fused-1024-turn.jpg)

## 固定图像的 GPU 梯度

用种子 42 原版导出的 19 张 8 位留出渲染和对应原片，分别在 Metal 上计算两种损失对**同一张渲染图**的梯度。参考图按 Brush 的三角滤波器缩放，权重均为 0.2。下表列出各场景中误差最大值。相对 L2 以参考梯度的 L2 范数为分母。[核对程序](benchmarks/brush-fused-photo.rs) · [逐图结果](benchmarks/brush-fused-1024.json)

| 场景 | 图数 | 损失绝对差 | 像素梯度最大绝对差 | 梯度相对 L2 误差 |
| --- | ---: | ---: | ---: | ---: |
| pipes | 2 | 3.28×10⁻⁷ | 1.50×10⁻⁹ | 3.58×10⁻⁵ |
| office | 4 | 2.09×10⁻⁷ | 1.03×10⁻⁹ | 4.21×10⁻⁵ |
| desk | 13 | 1.29×10⁻⁶ | 4.59×10⁻⁹ | 7.18×10⁻⁵ |

这项检查覆盖损失对 RGB 像素的反传。6,000 步训练还会更新高斯参数、复制和删除高斯，当前数据无法定位差异出现的步数。下一步从同一浮点模型和同一训练视角开始，对齐图像梯度与高斯参数更新，并在首次增点前后分别比较。[首次细化回放与结果](FUSED-REPLAY.md)

## 复现

使用 Brush v0.3.0 和 Web Scan 融合补丁构建一次，下列两组训练共用该二进制。为每次运行设置独立的 `RUN_DIR`，向 `SCENE_DIR` 提供含有 `images` 和稀疏模型的去畸变场景，分别设置 `SEED` 为 42、43，`FUSED` 为 0、1。[补丁与构建命令](BRUSH-FUSED-LOSS.md) · [Arthur Brussee 等，Brush，Apache-2.0](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486) · [Watanabe 与 Konno，SprintGS 附录 D.4](https://arxiv.org/html/2611.33796v1)

```sh
WEBSCAN_FUSED_LOSS="$FUSED" /usr/bin/time -l .tools/brush/brush_app_fused "$SCENE_DIR" \
  --seed "$SEED" --total-steps 6000 --max-splats 150000 --max-resolution 1024 \
  --refine-every 100 --growth-stop-iter 4800 --lr-opac 0.01 \
  --eval-split-every 8 --eval-every 6000 --eval-save-to-disk \
  --export-every 500 --export-path "$RUN_DIR" --export-name 'export_{iter}.ply'
```

要复核单张图，在已应用融合补丁的 Brush 源码目录下，将核对程序存为 `crates/brush-train/examples/fused_photo.rs`，执行以下命令。依次输出原版损失、融合损失、梯度最大绝对差和梯度相对 L2 误差。

```sh
cargo run --locked --release -p brush-train --example fused_photo -- "$RENDER_PNG" "$REFERENCE_JPG"
```

ETH3D 数据与相应截图归 Thomas Schöps 等作者，许可 CC BY-NC-SA 4.0。TUM RGB-D 数据与相应截图归 Jürgen Sturm 等作者，许可 CC BY 4.0。[ETH3D](https://www.eth3d.net/datasets) · [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [完整署名与许可](../THIRD_PARTY_NOTICES.md)
