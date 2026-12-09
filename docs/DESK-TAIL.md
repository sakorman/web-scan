# 桌面序列末端补拍

第 97 帧是上次误差最大的机位。固定相机和初始化后，补入后续 7 张使该帧提高 2.16 dB，但全组平均下降 0.088 dB。随后只补紧邻的第 98 张，目标提高 2.34 dB，均值提高 0.242 dB，13 个机位中有 6 个提高。暂时保留为采集假设，下一步换种子检查重复性。[上轮定位](DENSE-FIRST-SCALE.md) · [逐图分数、参考图摘要和配置](benchmarks/desk-tail.json)

| 补入 | 训练/留出 | 平均 PSNR / SSIM | 第 97 帧 | 高斯数 | SH3 字节 | 训练导出秒 | 含求姿和导入秒 |
|---|---|---|---|---:|---:|---:|---:|
| 0 | 84/13 | 25.681 / 0.8621 | 20.672 / 0.7766 | 92822 | 21907542 | 75.66 | 111.57 |
| 7 | 91/13 | 25.593 / 0.8631 | 22.834 / 0.8045 | 96419 | 22756434 | 76.21 | 112.10 |
| 1 | 85/13 | 25.924 / 0.8675 | 23.011 / 0.8188 | 93270 | 22013270 | 75.86 | 111.79 |

## 复现条件

TUM Freiburg1 desk 按时间取前 207 帧中的奇数帧，JPEG 质量 95。104 张 RGB 全部定位，无失败。固定 PINHOLE 参数 525、525、320、240，按零畸变处理，直接使用原画幅。新数据库导入及四线程 SIFT 用时 5.53 秒，上限 8192。顺序匹配范围 10，开启二次间隔和引导匹配，关闭回环，含几何验证 6.32 秒。增量注册、三角化、全局平差和写出合计 23.76 秒。运动捕捉只用于评分，20 ms 内关联 104 张，相似变换对齐后位置 RMSE 2.61 cm，旋转误差中位数 1.98°。自研求姿入口因缺少 OpenCV 导入失败，本轮统一使用 COLMAP 3.13.0。[Schönberger 等，BSD-3-Clause](https://github.com/colmap/colmap/tree/3.13.0)

从同一文本模型分别取按文件名排序的前 97、104、98 个相机，去掉二维观测和轨迹索引，保留全部 13993 个点的坐标与颜色。用 prepare 导入后调用 train_scene，Brush 0.3.0 在 Metal 上串行训练，种子 42，4000 步，长边 640，上限 15 万高斯。每八张从第一张开始留出，三组均核对相同 13 个文件名。分别计算 640×480 RGB 全图 PSNR 和有效窗口 SSIM（11×11 高斯，σ=1.5），再按机位等权平均。JSON 的 evaluation 为引擎原始值，表中使用保存图片重新评分。[训练入口](../scripts/benchmark_sfm_matching.py) · [Arthur Brussee 等，Apache-2.0](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486)

合计按每组分摊一次完整 SfM 35.61 秒，实际只执行一次。系统缓存沿用，计时覆盖求姿、位姿导入及训练导出，另行解包、整理文本模型和离线评分。全部照片参与求姿及初始点生成，结果只衡量训练照片选择。增加照片也改变了采样顺序和最终点数。单次密集序列结果不足以调整默认策略，ETH3D office、pipes 缺少这段连续补拍条件，本轮沿用既有基准。

## 同机位和漫游

第 97 帧有至少两个训练来源的轨迹数按补入 0、1、7 张依次为 183、203、232，覆盖小格为 87、87、90。更多共视轨迹在这里没有对应更高的目标分数。[共视计数](../scripts/benchmark_holdout_support.py) · [Jang 与 Pérez-Pellitero，CoMapGS](https://youngkyoonjang.github.io/projects/comapgs/)

从上到下是第 81、89、97 帧，从左到右为实拍、基线、补 1 张和补 7 张。

![同机位对照](screenshots/desk-tail.jpg)

Chrome 从第 97 帧切换漫游，向右拖动 42 像素、向下 11 像素。三组显示器边缘仍有拖影，键盘文字模糊，线缆附近有漂浮状条纹。此次转向未见明显大洞，遮挡面仍待检查。[基线](screenshots/desk-tail-97.jpg) · [补一张](screenshots/desk-tail-98.jpg) · [补七张](screenshots/desk-tail-104.jpg)

图片及衍生截图基于 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers 发布的 TUM RGB-D 数据，沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[数据来源](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
