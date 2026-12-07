# TUM desk 首次分裂尺度的多视角对照

首次分裂时保留父高斯尺度，在第 1,000 步带来的平均留出 PSNR 增益为 0.179 和 0.147 dB。到第 6,000 步，两次回放的差值分别为 +0.046 和 −0.013 dB，各有 6/13 个机位提高。此次只将分裂修改保留为实验补丁。[逐机位分数、输入哈希与模型统计](benchmarks/dense-first-scale.json) · [补丁](benchmarks/dense-first-scale.patch)

## 输入和评分

TUM Freiburg1 desk 连续 193 帧每两帧取一张，自研纯 RGB 流程定位 97/97 张，失败 0 张。使用固定针孔内参 fx=fy=525、cx=319.5、cy=239.5，以及零畸变近似。全部照片参与求姿，每八张留出一张，84 张用于训练高斯，13 张只用于渲染评分。每个方案在相同的 13 个机位渲染，与同一张 640×480 实拍图对齐。渲染 RGB 按 8 位量化后，逐图计算全图 PSNR 和 11×11 窗口 SSIM，再对照片等权平均。种子 42 和 43 共用同一套照片。[数据准备与原始求姿结果](TUM-DENSE-RGB.md)

## 连续训练

上次 ETH3D 测试从首次分裂回放至第 200 步，四个分支在分裂后重建了优化器。本次在 M5 Metal 上从同一份第 500 步 SH3 模型（12,568 个高斯）重新建立 Adam 并开始 6,000 步回放。按文件名循环读取相同训练视角。第 101 步正常分裂后复制优化器、学习率调度和模型，一个分支采用 Brush 默认的尺度缩小，另一个将本次分裂出的父、子尺度恢复为分裂前的值。核对第 101 步的两份 PLY，59 个浮点属性中只有三个尺度分量有差异。此后每 100 步按原规则细化，第 4,800 步结束增长，高斯预算 150,000。两种子颠倒分支顺序，串行训练。后续细化使用上游的随机父点采样，最终点数也随之变化。[上次实验](SPLIT-ATTRIBUTES.md) · [已有提交](https://github.com/sakorman/web-scan/commit/9f37d45)

| 种子 | 回放步数 | 默认 PSNR / SSIM | 保留父尺度 PSNR / SSIM | PSNR 提高的机位 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 101 | 18.3295 / 0.683193 | 18.2760 / 0.684409 | 7/13 |
| 42 | 200 | 18.4208 / 0.690886 | 18.4959 / 0.694436 | 10/13 |
| 42 | 1000 | 20.5596 / 0.756631 | 20.7391 / 0.755692 | 9/13 |
| 42 | 6000 | 24.4196 / 0.839022 | 24.4659 / 0.839365 | 6/13 |
| 43 | 101 | 18.2790 / 0.683153 | 18.2573 / 0.683613 | 6/13 |
| 43 | 200 | 18.4566 / 0.693356 | 18.5208 / 0.695604 | 10/13 |
| 43 | 1000 | 20.7597 / 0.758422 | 20.9070 / 0.758727 | 11/13 |
| 43 | 6000 | 24.4453 / 0.839485 | 24.4325 / 0.839095 | 6/13 |

## 时间和模型

复用已求得的相机，本轮额外 SfM 耗时为 0 秒。下表为分支计时，包含第 101 步以后的评估、训练和导出。每个种子另有图像读取和共同的前 101 步，两次完整进程分别用时 260.03 和 257.47 秒。无新上传、冷启动端到端或峰值内存测量。设备和系统缓存沿用前次运行。[原采集配置与 SfM 耗时](TUM-DENSE-RGB.md)

| 种子 | 分支 | 最终高斯数 | 完整 SH3 PLY 字节 | 分支耗时（秒） |
| ---: | --- | ---: | ---: | ---: |
| 42 | 默认 | 147,062 | 34,708,183 | 129.023 |
| 42 | 保留父尺度 | 146,659 | 34,613,075 | 127.598 |
| 43 | 默认 | 147,415 | 34,791,491 | 126.877 |
| 43 | 保留父尺度 | 146,590 | 34,596,791 | 128.587 |

实验开始前约定，两次回放的最终平均 PSNR 与 SSIM 均提高，且各有至少 7/13 个机位的 PSNR 提高，再扩大到 ETH3D。实测未达条件，放弃统一保留父尺度。此结果仅覆盖一段高重叠桌面序列及一次分裂。下一步可对后续增密记录各机位的残差，检查远端视角与近景的误差是否集中在不同阶段。

## 同机位画质和漫游

下图按时间选第 1、7、13 个留出机位，列依次为原片、默认模型、保留父尺度模型，均取种子 42 的最终输出。中间机位的桌面小件和线缆较清楚，末帧两组的显示器边缘均有拖影，键盘与标签的小字仍然模糊。

![三个留出机位的实拍与两份模型](screenshots/dense-first-scale-photo.jpg)

从同一拍摄机位进入查看器，向右拖动 45 像素并向上 6 像素。两组前景键盘都较模糊，屏幕周围有重影。本次小幅转向中未见明显的大面积空洞，仍无法据此评价整条轨迹或遮挡面。

![同机位转向后的两个模型](screenshots/dense-first-scale-turn.jpg)

## 复现和来源

使用 Arthur Brussee 等人的 Brush v0.3.0（Apache-2.0），安装融合损失补丁与固定视角回放示例后，再应用本次独立补丁。原版损失路径使用下述环境变量。每次提供新的输出目录。输入照片、相机、起始模型和实验补丁的哈希见结果文件。[上游版本](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486) · [构建与回放示例](FUSED-REPLAY.md)

```sh
git apply "$WEB_SCAN/docs/benchmarks/dense-first-scale.patch"
cargo build --locked --release -p brush-process --example fused_replay
WEBSCAN_FUSED_LOSS=0 target/release/examples/fused_replay run "$SCENE_DIR" "$INITIAL_PLY" "$NEW_OUTPUT_42" 42
WEBSCAN_FUSED_LOSS=0 target/release/examples/fused_replay run "$SCENE_DIR" "$INITIAL_PLY" "$NEW_OUTPUT_43" 43
```

Rota Bulò、Porzi 和 Kontschieder 分析了增密引起的渲染偏差。gsplat 公开实现中的分裂同时调整位置与尺度。本次比较只单独改变尺度，使用 Brush 的 Metal 实现。[Revising Densification in Gaussian Splatting](https://arxiv.org/abs/2404.06109) · [gsplat 分裂实现](https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/strategy/ops.py)

图片与衍生截图使用 TUM RGB-D 的 CC BY 4.0 许可。数据作者为 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers。[数据集和许可](../THIRD_PARTY_NOTICES.md)
