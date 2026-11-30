# 连续 RGB 照片的单目位姿实验

本地离线入口从有序 JPEG 恢复相机和带颜色的稀疏点，输出可交给 Web Scan 导入器和 Brush。输入只用照片、照片顺序和一组固定针孔内参。Apple Metal 执行图像金字塔和双向稀疏 Lucas–Kanade 光流。CPU 用 OpenCV 完成 SIFT、几何验证、两视图初始化、PnP 与三角化，并通过六相机滑窗联合精化相机和三维点。求姿过程不调用 COLMAP 求解器。对应关系见[实验入口](../scripts/ordered_rgb_pose.py)、[Metal 内核](../scripts/rgb_metal_flow.metal)和[滑窗精化](../scripts/rgb_local_bundle.py)。

## 实拍定位

Apple M5，PyTorch 2.14.1，OpenCV 4.13.0，pycolmap 3.13.0。每组一次，用新目录，串行运行。下表秒数从初始化到导出稀疏模型，不含解释器启动。磁盘与着色器缓存未清空。COLMAP 使用新数据库、同一批照片和同一组固定内参，CPU 四线程提取 SIFT，desk 顺序匹配，office 和 pipes 穷举匹配。两条路线均直接使用现有 JPEG，采用零畸变近似。这是单机实验。

| 场景 | 输入与固定内参（fx, fy, cx, cy，OpenCV 像素坐标） | OpenCV 光流，张 / 秒 | Metal 光流，张 / 秒 | Metal 加可选描述子恢复，张 / 秒 / 稀疏点 | COLMAP，张 / 秒 / 稀疏点 |
| --- | --- | ---: | ---: | ---: | ---: |
| TUM desk | 96 张，640×480，525 / 525 / 319.5 / 239.5 | 31 / 2.63 | 24 / 3.36 | 24 / 7.30 / 2894 | 96 / 17.61 / 13581 |
| ETH3D office | 26 张，1600×1067，889 / 889 / 799.5 / 533 | 5 / 2.23 | 8 / 2.70 | 17 / 5.23 / 659 | 26 / 8.35 / 2550 |
| ETH3D pipes | 14 张，1600×1067，同 office | 3 / 1.47 | 3 / 1.83 | 6 / 3.41 / 718 | 14 / 5.46 / 1862 |

在 3×2 像素的合成平移上，Metal 找回三个测试点，最大坐标误差小于 0.006 像素。实拍每对照片的光流点数有限，当前 Metal 实现与 OpenCV CPU 实现的窗口及边界处理也有差异。三组实拍中 Metal 光流路线总耗时均高于 CPU。

滑窗精化前后，desk 的 Metal 覆盖从 17 张提高到 24 张。再启用描述子恢复时，office 和 pipes 选中了 CPU 描述子图求出的模型，分别多找回 9 张和 3 张。desk 仍选光流模型，额外耗时 3.75 秒。按照片名称从零编号，最终 desk 缺 24–95，office 缺 10–15、19、23、24，pipes 缺 3–8、12、13。COLMAP 三组均全数定位。

desk 的运动捕捉真值仅用于评估。比较两者共同定位的前 24 张，按时间戳关联并以相似变换对齐相机中心。实验位姿的位置 RMSE 为 28.73 厘米、旋转误差中位数 161.04°，COLMAP 为 2.20 厘米、4.68°。这组初始图像编号为 2 和 3，累计的轨迹误差足以排除生产使用。后续优先测试多对候选初始化，用独立第三视图验证姿态，再检查重定位后的跨片段一致性。[全局 SfM 论文，Pan 等，ECCV 2024](https://arxiv.org/abs/2407.20219v2) · [GLOMAP 参考实现，BSD-3-Clause](https://github.com/colmap/glomap)

## 同视角 3DGS 重建

六次串行使用本地 Brush 0.3.0，1000 步、长边 512、最多 150000 个高斯，导出完整 SH3。每个场景先取两种方法共同定位的照片，再从完整 COLMAP 模型移除其余相机及失去支持的观测。两组使用同名的训练和留出照片，训练每八张留出一张。SfM 已看过留出照片。两组针孔内参、画幅、评估照片相同，估计的外参和初始点不同。表中 PSNR / SSIM 为 Brush 在留出画幅上的均值。端到端耗时是独立求姿、导入和训练导出的分段之和，未计基线裁切子集的时间。

| 场景与方法 | 训练 / 留出 | 评分尺寸 | PSNR / SSIM | 实际高斯 | PLY 字节 | 训练与导出 / 分段合计（秒） |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| desk 实验 | 21 / 3 | 512×384 | 16.51 / 0.6336 | 4825 | 1140249 | 8.47 / 15.87 |
| desk COLMAP | 21 / 3 | 512×384 | 19.99 / 0.7812 | 8257 | 1950201 | 8.61 / 26.34 |
| office 实验 | 14 / 3 | 512×341 | 18.89 / 0.7804 | 937 | 222680 | 7.33 / 12.64 |
| office COLMAP | 14 / 3 | 512×341 | 18.77 / 0.8144 | 2670 | 631669 | 7.32 / 15.76 |
| pipes 实验 | 5 / 1 | 512×341 | 21.01 / 0.7368 | 1061 | 251945 | 7.17 / 10.62 |
| pipes COLMAP | 5 / 1 | 512×341 | 22.33 / 0.7859 | 2169 | 513433 | 7.59 / 13.10 |

desk 留出 0、8、16，office 留出 0、8、25，pipes 仅留出 0。office 的 PSNR 高 0.12 dB，但 SSIM 低 0.034，首张图的窗框更模糊。desk 显示器和键盘轮廓退化，pipes 底部管件难以分辨。三图从左到右为原照片、COLMAP 位姿模型、实验位姿模型。

![desk 首张留出视角](screenshots/ordered-rgb-desk.jpg)

![office 首张留出视角](screenshots/ordered-rgb-office.jpg)

![pipes 首张留出视角](screenshots/ordered-rgb-pipes.jpg)

## 漫游转向对照

复用上表六份 SH3 模型。每个模型从首张照片对应的相机位置进入室内漫游，在 640×240 像素的画布中向右拖动 118 像素、向下拖动 24 像素。图中左列使用实验位姿，右列使用 COLMAP 位姿，两列都由 Brush 训练。

- desk 的实验模型仍能辨认右侧显示器和蓝盒，左侧显示器底座与键盘键位模糊。COLMAP 模型能分辨两台显示器及更多按键。
- office 的实验模型中，窗框横档消失在墙面里。COLMAP 模型仍能分辨窗框的横档和中间竖框。首张照片上的纹理退化在转向后依然可见。
- pipes 的两个模型都能辨认竖管和红色阀门。实验模型的下部管件与绿色前景混在一起，COLMAP 模型的回弯轮廓较完整。两种结果在画面右缘均有大块缺少细节的区域。

![六份模型在首张照片位置向右下转向后的浏览器画面](screenshots/ordered-rgb-walk.jpg)

此次仅比较一次原地转向。沿路径移动时的遮挡变化、空洞范围和漂浮物仍待验证。默认纯照片流程继续使用 COLMAP，后续优先验证两视图初始化。

## 本机复现

在仓库根目录运行。照片按文件名排序，请使用补零序号、正向 JPEG、固定分辨率和经标定的单一镜头。内参对应原图像素，左上像素中心坐标为零。实验环境已有 OpenCV；新环境可安装可选依赖 `pip install -e '.[ordered-pose]'`。Metal 版本需要支持 `torch.mps.compile_shader` 的 PyTorch 与 Apple GPU。CPU 对照使用 `--flow cpu`。去掉 `--descriptor-recovery` 可单测光流路线。输出目录须为新目录。

```sh
.venv/bin/python -m scripts.ordered_rgb_pose \
  --images /path/to/ordered-desk-jpegs --intrinsics 525 525 319.5 239.5 \
  --flow metal --descriptor-recovery --out .data/benchmarks/desk-ordered-rgb
.venv/bin/python -m webscan.import_poses .data/benchmarks/desk-ordered-rgb --name "连续 RGB 实验"
```

带 OpenCV 的完整后端测试通过 379 项。几何回归覆盖稀疏点与图像观测的双向索引、半像素坐标约定、滑窗重投影误差和缺少视差时的拒绝行为。

每次输出包含已定位照片、COLMAP 文本格式稀疏模型及 `pose-report.json`，后者记录缺失照片、种子图像编号、选中路线和分阶段耗时。实验不进入网站默认重建流程。[OpenCV 多视图几何](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) · [PyTorch Metal 着色器接口](https://docs.pytorch.org/docs/stable/generated/torch.mps.compile_shader.html)

ETH3D 数据及衍生截图来自 Thomas Schöps 等，遵循 CC BY-NC-SA 4.0。TUM RGB-D 来自 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers，数据及衍生截图遵循 CC BY 4.0。[ETH3D](https://www.eth3d.net/datasets) · [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [许可与依赖署名](../THIRD_PARTY_NOTICES.md)
