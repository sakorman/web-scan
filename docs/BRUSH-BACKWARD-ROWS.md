# 反向光栅化的像素分配

Apple M5 上，Brush 的反向传播曾在密集桌面场景占用每步约 6.5–9.7 毫秒。为检查图像内存读取的成本，本次从相同的 Brush v0.3.0 源码分别编译了原版和一份修改反向光栅化着色器的引擎。原版按 Morton 顺序给每个线程四个相邻像素。实验版让相邻线程沿扫描线读取，每个线程负责四行组中的四个像素，保留每个 16×16 图块的 64 个线程、前向公式及梯度规约。两种顺序可能改变浮点累加舍入。[历史阶段耗时](STAGE-PROFILE.md) · [实验补丁](benchmarks/brush-backward-rows.patch) · [上游源码与版本](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486)

## 同模型更新 500 步

每组从同一个 2500 步 SH3 PLY 重新初始化优化器，按第 2500 至 3000 步的调度再更新 500 步。输入均为 RGB；复用相机与图片，新增 SfM 时间为零。pipes、office、desk 分别定位 14/14、26/26、97/97 张，失败视角均为零。分别有 12/2、22/4、84/13 张训练/留出图，留出片参与过求姿。ETH3D 使用共享 RADIAL 求姿和去畸变针孔图；TUM 使用固定针孔内参和自研位姿。训练与评分长边 512，ETH3D 评分画幅 512×341，desk 为 512×384。高斯上限 50000，默认 SH3、每 100 步细化、2400 步结束增长。公开的逐次数据包含实际相机、原始模型摘要、评估照片和时间。[逐次结果](benchmarks/brush-backward-rows.json) · [实拍位姿基线](TUM-DENSE-RGB.md)

每个引擎先在 pipes 预热 10 步，两轮正式配对分别以原版和候选先行。每个场景各两次，每对共享种子 42 或 43。下表是进程启动至退出的平均秒数，含读取、500 步更新、留出评估与导出。系统及 Metal 缓存沿用。测试期间串行使用 GPU，浏览器漫游在训练结束后执行。未测从上传到首屏的端到端耗时、峰值内存或单内核 GPU 时间。

| 场景 | 原版秒 | 按行秒 | 原版 / 按行 PSNR (dB) | 原版 / 按行 SSIM | 两版实际高斯 | 两版 PLY 字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pipes | 4.617 | 4.551 | 19.176 / 19.130 | 0.79563 / 0.79493 | 11,725 | 2,768,650 |
| office | 4.896 | 4.790 | 21.782 / 21.954 | 0.88763 / 0.89175 | 14,595 | 3,445,970 |
| desk | 7.453 | 7.427 | 23.928 / 23.878 | 0.83391 / 0.83333 | 45,718 | 10,790,998 |

上游 tiny、basic、mix 三份张量参考用例通过，测试逐项检查渲染图像、投影和五类参数梯度。GPU 计算通过 Rust、WGPU 与 Metal 执行。两个 ETH3D 场景的两次计时均略短。desk 第二次从 7.246 秒升至 7.364 秒，均值只降 0.35%。证据支持保留可复现的实验补丁；替换默认引擎仍缺少稳定吞吐收益。下一轮优先验证融合损失与图像梯度能否减少中间缓冲区读写。SprintGS 的融合损失、Faster-GS 的反向与优化器融合都提供了可比较的实现思路。PERF-GS 作者列出 M2 经 MoltenVK 运行，未给出 Mac 性能基准。[SprintGS v1，Watanabe 与 Konno](https://arxiv.org/abs/2611.33796v1) · [Faster-GS，Hahlbohm 等](https://github.com/nerficg-project/faster-gaussian-splatting) · [EA 的 PERF-GS](https://github.com/electronicarts/perf-gs)

## 不透明度学习率对照

同一批照片上，发布版 Brush 的原始不透明度学习率为 0.010。独立实验把它提高到 0.025，每次从同一份 SfM 稀疏点开始训练 3000 步，分别用种子 42、43，基线与候选交换先后。每 1000 步保存同视角评估，每 500 步导出，其他训练参数沿用上节配置。下表为 3000 步的两次平均。原生评估使用相同的留出图和评分画幅。[FastGS 的不透明度学习率参数，Ren 等](https://github.com/fastgs/FastGS#--opacity_lr)

| 场景 | 0.010 / 0.025 秒 | 0.010 / 0.025 PSNR (dB) | 0.010 / 0.025 SSIM | 平均高斯数，约 |
| --- | ---: | ---: | ---: | ---: |
| pipes | 24.38 / 25.22 | 19.260 / 18.759 | 0.79356 / 0.77943 | 11,622 / 10,686 |
| office | 25.89 / 25.64 | 21.947 / 20.349 | 0.89003 / 0.87254 | 14,604 / 13,074 |
| desk | 37.49 / 35.57 | 23.987 / 23.959 | 0.83502 / 0.83641 | 45,745 / 41,932 |

较高学习率使三个场景的点数均下降，office 与 pipes 的留出画质同时下降，放弃该设置。下图依次展示留出原片、两档学习率和两种内核的结果。pipes 前景管件右侧与反光地面均有拖影，office 墙面有亮度差，desk 的细小键位仍模糊。转向截图从同一拍摄机位向右拖动 45 像素、向上 6 像素，只覆盖这一小段运动。

![同机位原片及两种学习率和两种内核](screenshots/brush-backward-camera.jpg)

![两个实验各自的基线和候选在转向后的结果](screenshots/brush-backward-turn.jpg)

## 复现

在 Brush 的 `v0.3.0` 源码目录下先用 `cargo build --locked --release -p brush-app --bin brush_app` 构建并另存基线。用 `git apply /path/to/brush-backward-rows.patch` 应用补丁，以相同命令构建候选。数值参考测试使用 `cargo test --locked --release -p brush-bench-test --lib reference::test_reference`，本次在测试文件关闭了可选 Rerun 显示连接。可以通过 `WEBSCAN_BRUSH` 指定实验可执行文件。复测 500 步时将同一份模型命名为输入目录下的 `init.ply`，相机及图片分别保存在 `sparse/`、`images/`，输出目录须独立。两版共用以下参数。

```sh
brush_app "$DATASET" --seed 42 --start-iter 2500 --total-steps 3000 \
  --max-splats 50000 --max-resolution 512 --refine-every 100 --growth-stop-iter 2400 \
  --eval-split-every 8 --eval-every 3000 --eval-save-to-disk \
  --export-every 500 --export-path "$OUTPUT" --export-name 'export_{iter}.ply'
```

补丁基于 Arthur Brussee 与 Brush 贡献者的 Apache-2.0 实现。ETH3D 图像与衍生截图由 Thomas Schöps 等提供原始数据，采用 CC BY-NC-SA 4.0；TUM RGB-D 由 Jürgen Sturm 等发布，采用 CC BY 4.0。[Brush 许可](../licenses/brush-Apache-2.0.txt) · [数据作者与许可](../THIRD_PARTY_NOTICES.md)
