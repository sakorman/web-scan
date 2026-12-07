# 分裂后的位置偏移对留出视角的影响

在同一次高斯分裂中，把两个子高斯移向原中心，分别保留原偏移、减半和归零。减半后，pipes 的平均留出 PSNR 提高 0.301 dB，office 下降 0.030 dB。两组的运行间波动都缩小，但各机位的收益不一致，放弃统一减半。[逐次数据和逐视角评分](benchmarks/split-offset.json)

## 对照方法

Apple M5 上串行回放八次。每次先执行 Brush 原始细化，记录分裂前中心，再在 Metal 上按比例缩放同一批子高斯的实际偏移。每次内三份完整 SH3 PLY 已逐行核对，除 xyz 外的 56 个浮点字段逐字节一致。不同回放各自抽样。零偏移仍包含原来的裁剪、尺度缩小和不透明度调整。

沿用此前的 500 步模型，重建优化器，按文件名顺序循环训练 101 次，使用 6,000 步学习率调度、15 万高斯上限、种子 42。每个场景的原版和融合损失各重复两次。共享 RADIAL 相机求姿后使用去畸变图，所有照片参与求姿，无定位失败。pipes 定位 14/14 张，12 张训练、2 张留出，1024×682。office 定位 26/26 张，22 张训练、4 张留出，1024×683。[相机、划分和起始模型](FUSED-REPLAY.md)

每次先对所有留出机位取平均，再统计四次运行的均值和 PSNR 极差。表中评分紧接首次细化，尚未继续优化。

| 场景 | 阶段 | PSNR（dB） | SSIM | PSNR 极差（dB） |
| --- | --- | ---: | ---: | ---: |
| pipes | 细化前 | 17.4033 | 0.73804 | 0.0005 |
| pipes | 原偏移 | 16.0143 | 0.71640 | 1.6842 |
| pipes | 半偏移 | 16.3151 | 0.72220 | 1.3282 |
| pipes | 零偏移 | 16.5730 | 0.72568 | 0.7643 |
| office | 细化前 | 18.4543 | 0.81908 | 0.0027 |
| office | 原偏移 | 18.1795 | 0.81527 | 0.8606 |
| office | 半偏移 | 18.1491 | 0.81563 | 0.7127 |
| office | 零偏移 | 18.1160 | 0.81498 | 0.6357 |

按同一次运行、同一机位配对，半偏移在 pipes 的 8 次比较中有 7 次 PSNR 上升，在 office 的 16 次中有 7 次上升，最大下降 0.435 dB。零偏移仍有明显波动。下一步在同一细化前状态上分别检查尺度缩小和不透明度调整，并跟踪后续训练能否恢复细节。

pipes 从 2,473 个高斯增至 2,652–2,653 个，office 从 3,238 个增至 3,462–3,463 个。每份模型字节数见逐次数据。每次进程用时 1.64–5.20 秒，包含加载、训练、四轮评分和多份模型导出，沿用系统缓存。复用 SfM，未测上传至下载的总耗时。实验额外保留一份中心坐标，峰值内存未测。

## 同机位查看

第 8 张原片与三档偏移的对照，取各场景第一次原版回放。两组均为早期模型。管道和墙面仍有明显混色，office 的白板轮廓很淡。

![原片、原偏移、半偏移和零偏移](screenshots/split-offset-photo.jpg)

从相同机位向右拖动 45 像素、向上 6 像素。转向后管件边缘仍有拖影，三档都难以辨认细节。检查范围限于这段转向。

![原偏移、半偏移和零偏移的转向对照](screenshots/split-offset-turn.jpg)

## 复现

按上轮步骤准备 Brush v0.3.0、融合补丁和回放示例，再在 Brush 源码根目录应用本轮增量补丁。每次使用独立输出目录，同一场景复用起始 PLY。设置 `WEBSCAN_FUSED_LOSS` 为 0 或 1，各运行两次。[回放示例](FUSED-REPLAY.md) · [增量补丁](benchmarks/split-offset.patch) · [Arthur Brussee 等，Brush，Apache-2.0](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486) · [3DGS 原论文](https://arxiv.org/abs/2308.04079)

```sh
git apply "$WEB_SCAN/docs/benchmarks/split-offset.patch"
cargo build --locked --release -p brush-process --example fused_replay
target/release/examples/fused_replay run "$SCENE_DIR" "$INITIAL_PLY" "$NEW_OUTPUT"
```

ETH3D 照片及衍生截图署名 Thomas Schöps 等作者，许可 CC BY-NC-SA 4.0。[数据与许可](../THIRD_PARTY_NOTICES.md)
