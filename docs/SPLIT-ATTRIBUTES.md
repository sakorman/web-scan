# 首次分裂时的尺度与不透明度

在 Apple M5 上固定同一次分裂选中的高斯、位置偏移和相机，分别恢复分裂前的尺度、不透明度，或同时恢复两项。首次分裂后，仅保留原尺度提高了两个场景的平均留出 PSNR。继续更新 99 步后，pipes 只剩 0.174 dB 的优势，office 低于默认值 0.108 dB。三种方案均未达到两组场景持续获益的要求，精细档继续采用 Brush 的分裂规则。[逐张评分、输入摘要与点数](benchmarks/split-attributes.json)

## 结果

在每个场景、每次运行中，对全部留出照片逐张计算 PSNR、SSIM，再对机位取平均。下表汇总每个场景四次运行的均值。第 101 步是首次分裂完成时，第 200 步是分裂后又训练 99 步、下次细化前。数值为 PSNR（dB）/ SSIM。

| 场景 | 阶段 | 默认 | 保留原尺度 | 保留原不透明度 | 两项均保留 |
| --- | --- | ---: | ---: | ---: | ---: |
| pipes | 第 101 步 | 15.797 / 0.71781 | 16.681 / 0.73017 | 16.341 / 0.72337 | 16.876 / 0.72971 |
| pipes | 第 200 步 | 16.685 / 0.73015 | 16.859 / 0.72854 | 16.667 / 0.72799 | 16.775 / 0.72465 |
| office | 第 101 步 | 18.237 / 0.81912 | 18.476 / 0.81940 | 18.422 / 0.81946 | 17.415 / 0.80794 |
| office | 第 200 步 | 18.818 / 0.82700 | 18.709 / 0.82705 | 18.756 / 0.82710 | 18.515 / 0.82534 |

四次运行共用相同的留出照片。第 200 步只保留原尺度时，pipes 的两个机位合计 8 次配对中有 4 次 PSNR 上升，office 的四个机位合计 16 次中有 8 次上升。pipes 的平均 SSIM 同时下降 0.00161。只保留原不透明度，两组的平均 PSNR 最终均略低于默认值。下一步在高重叠 RGB 桌面序列上增加留出机位，以正常连续训练保留 Adam 状态，检查早期视角差异能否持续到成品。

## 方法和范围

ETH3D pipes 定位 14/14 张，训练 12 张、留出 2 张，评分尺寸 1024×682。office 定位 26/26 张，训练 22 张、留出 4 张，评分尺寸 1024×683。两组均无定位失败，使用共享 RADIAL 内参求姿后去畸变。留出照片参与上游 SfM，未参与高斯训练。沿用同一场景的第 500 步浮点 SH3 模型，重建优化器，按文件名顺序循环训练，步数调度总长 6,000，高斯预算 150,000，种子 42。每组重复原版和融合损失各两次。[相机与固定视角回放](FUSED-REPLAY.md) · [位置偏移对照](SPLIT-OFFSET.md)

默认分裂将尺度除以 √2，将每个子高斯的不透明度设为 1 − √(1 − α)。第 101 步在同一次实际细化结束后，从相同模型生成四个分支，GPU 上分别恢复父高斯的指定属性。逐行比较四份 PLY，核对尺度三个分量与不透明度之外的全部字段完全一致，组合分支的两个属性分别与单项分支逐字节一致。

第 101 至 200 步的四个分支都重新初始化 Adam、学习率调度器和 GPU 随机种子，并使用相同训练视角序列。实验没有继承分裂前的动量，期间没有第二次增点。这限制了对正常连续训练的外推。八次串行运行的单次进程耗时 5.01–14.77 秒，包含图像读取、前 101 步、四组各 99 步训练、全部评估和额外导出。SfM 直接复用，未测上传到下载的完整耗时或峰值内存。pipes 从 2,473 个高斯增至 2,652–2,653 个，office 从 3,238 个增至 3,461–3,463 个，每次的四个分支点数和完整 SH3 PLY 字节数相同。

## 同机位与转向

第 8 张留出原片和四组第 200 步渲染，依次为默认、保留原尺度、保留原不透明度及两项均保留。pipes 的细管边缘仍然模糊，office 的白板大部分轮廓尚未恢复。

![第 200 步四组模型与留出照片](screenshots/split-attributes-photo.jpg)

从相同拍摄机位向右拖动 45 像素、向上 6 像素后，管道周围仍有混色，office 墙面细节稀少。截图为各场景第一次原版回放，范围限于图示机位。

![第 200 步四组模型同起点转向](screenshots/split-attributes-turn.jpg)

## 复现和资料

在带融合补丁的 Brush v0.3.0 源码中安装上轮的固定视角回放示例，再单独应用本次补丁。每次选择独立输出目录，原版和融合损失各运行两次。[回放程序及构建说明](FUSED-REPLAY.md) · [本次补丁](benchmarks/split-attributes.patch) · [Brush v0.3.0，Arthur Brussee 等，Apache-2.0](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486)

```sh
git apply "$WEB_SCAN/docs/benchmarks/split-attributes.patch"
cargo build --locked --release -p brush-process --example fused_replay
WEBSCAN_FUSED_LOSS=0 target/release/examples/fused_replay run "$SCENE_DIR" "$INITIAL_PLY" "$NEW_OUTPUT"
```

Rota Bulò、Porzi 和 Kontschieder 分析了增密时复制高斯带来的不透明度偏差，gsplat 提供可选的不透明度修正。本实验直接测 Brush 在 Metal 上分裂后各属性的贡献。[Revising Densification in Gaussian Splatting](https://arxiv.org/abs/2404.06109) · [gsplat 实现](https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/strategy/ops.py)

ETH3D 图片与衍生截图署名 Thomas Schöps 等，许可 CC BY-NC-SA 4.0。[数据集和许可](../THIRD_PARTY_NOTICES.md)
