# Changelog

按日期倒序记录每轮改动、验证结果和已知限制。未采用的实验也保留结论，详细配置、截图与测量数据链接到对应报告。历史条目依据提交和当时的测试记录补录，不补造没有测过的结果。

## 2027-01-01

### 第 46 轮密集 MPS 匹配描述子总量门控与批量 GPU 回传优化

- **问题**：第 45 轮 [`21f1013`](https://github.com/sakorman/web-scan/commit/21f1013) 仅按图像数 `>= 48` 启用 PyTorch MPS 子进程，使低特征密度序列（如 96 帧 `256×192` `ARKitScenes 47333462`，共 `22,907` 个描述子）从 `0.017 s` C++ 穷举退化为 `5.86 s`；同时 `webscan/mps_match.py` 对通过初筛的每对图分别执行 `4` 次 `.cpu().numpy()` 同步回传，额外耗费 `1.36 s`。
- **方案**：在 [webscan/reconstruction.py](webscan/reconstruction.py) 新增 `DENSE_MPS_MATCH_MIN_DESCRIPTORS = 48_000` 门控与 `_has_sufficient_descriptors()`，低于门槛保留 C++ `match_exhaustive`；在 [webscan/mps_match.py](webscan/mps_match.py) 将匹配批尺寸调为 `128` 并改为单批 `torch.cat` 拼接回传 Top-4 候选矩阵，与原输出保持逐字节完全等价。
- **实测结果**：同条件连测两次 `match_images(image_count=96)`，`ARKitScenes` 从 `5.857 → 0.017 s`（提速 `344×`）；`TUM desk` 从 `14.485 → 11.497 s`（`-20.6%`，快于 C++ `13.29 s`）；`TUM xyz` 从 `20.562 → 15.967 s`（`-22.3%`），且两场景 `matches` 与 `two_view_geometries` 逐行二进制 `matches_exact=True, tvg_exact=True`（下游建图及第 45 轮 `ABBAAB` 画质零改变）。[完整实测](docs/ROUND46-20270101.md)
- **回归验证**：`tests/test_matching.py` 新增描述子门槛单测，`pytest tests/ -q` `414 passed, 1 skipped`、`npm run test:web` `26/26`、`npm run build` 通过（`1.24 s`）。

## 2026-12-30

### 第 45 轮密集场景离线 VLAD Top-36 与 Metal MPS Top-4 极线引导匹配

- **问题**：96 帧 `OPENCV` 密集重访序列（`TUM xyz`）全配对穷举生成 `4,200` 对、`1,785,039` 条匹配，使匹配+建图拖慢至 `~65 s`（完整 SfM `72.19 s`），而直接关闭极线引导匹配会导致大斜扫序列丢失回环稀疏点。
- **方案**：在 [webscan/mps_match.py](webscan/mps_match.py) 与 [webscan/reconstruction.py](webscan/reconstruction.py) 为 `>= 48` 帧且支持 Apple Metal (`mps`) 的 `exhaustive` 路径引入子进程隔离的 32 簇 VLAD Top-`36` 视觉相似选对、MPS `float16` 双向 Top-`4` 初筛与零重复乘向量化 Sampson 极线引导精化（`< 48` 帧与无 `mps` 环境维持 C++ `match_exhaustive`），并在 [webscan/sfm_cache.py](webscan/sfm_cache.py) 纳入缓存签名。
- **实测结果**：双场景 3 对共 12 次严格交错 `ABBAAB`（冷启动 SfM + `1024px / 6,000` 步 `brush_app_fused` + `512px` 原始域 `compare_raw_quality`）均全部 `96/96` 注册：`TUM xyz` 匹配从 `30.07 → 16.95 s`（`-43.6%`）、总 SfM `72.19 → 54.78 s`（`-24.1%`）、端到端 `149.94 → 133.62 s`（`-16.32 s`）、稀疏点 `9,961 → 12,141`（`+21.9%`）、Sim3 中心 RMSE `0.961 → 0.923 cm`（`-4.0%`）、旋转 `1.195° → 1.070°`（`-10.5%`）、原图留出 **`+0.11299 dB / +0.00050 SSIM`**（3/3 PSNR 全正）；`TUM desk` 匹配 `13.29 → 12.51 s`、稀疏点 `16,391 → 18,890`（`+15.2%`）、Sim3 误差 `1.548 → 1.489 cm / 1.091° → 1.038°`、原图留出 **`+0.04240 dB / +0.00182 SSIM`**，代价为多建 `+2.5k` 稀疏点使 `TUM desk` 端到端略增 `+2.99 s`（`132.82 → 135.81 s`）。[完整报告与截图](docs/ROUND45-20261230.md)
- **回归验证**：`pytest tests/ -q` `413 passed, 1 skipped`、`npm run test:web` `26/26`、`npm run build` 通过（`1.09s`）。

### 第 44 轮 SIFT 匹配器、静止过滤与三角化/BA 收敛阈值 CPU 筛查（未改动代码）

基于 [`5883361`](https://github.com/sakorman/web-scan/commit/5883361) 完成四类此前未测的 COLMAP 3.13.0 参数对照（均未通过零退化门槛，未更新代码或推送）：`SiftMatchingOptions.cpu_brute_force_matcher=True` 使 `pipes / office / TUM desk` 匹配耗时暴涨 `7.2×–10.9×`；`SiftMatchingOptions.max_distance=1.0` 未增加通过图对且使 `TUM desk` 匹配由 `14.00 → 15.03 s` 变慢；`create_max_angle_error=3.0`、`re_max_trials=2`、`init_min_tri_angle=10.0` 均拖慢建图，`ba_local_min_tri_angle=4.0` 差异在 `3.4%` 噪声内，放宽 refinement 容差虽在 `TUM xyz` 缩短建图+收口 `-3.64 s` 却抬高 `office` 重投影误差（`0.707 → 0.720 px`）；`TwoViewGeometryOptions.filter_stationary_matches=True` 导致 `pipes` 重投影恶化（`0.5756 → 0.5967 px`）且 `TUM desk` Sim3 误差微升。详见 [第 44 轮记录](docs/ROUND44-20261230.md)。

## 2026-12-29

### 第 43 轮密集 `OPENCV` BA 核函数、求解器、块配对、阈值与 `OMP_NUM_THREADS` 筛查（未改动代码）

基于 [`5883361`](https://github.com/sakorman/web-scan/commit/5883361) 在 96 帧 `TUM desk` 与 `TUM xyz` 上完成六项 COLMAP 3.13.0 CPU 筛查，均维持现行配置不变：末轮全局 BA 维持 `LossFunctionType.TRIVIAL`（`2.16–2.47 s`，`SOFT_L1`/`CAUCHY` 慢至 `3.98–7.66 s` 且双场景中心 RMSE 均升高）与 `max_num_images_direct_dense_cpu_solver=50`（`tum_xyz` `2.78 s` 优于 `120` 的 `3.21 s`）；`block_size=100` 在清醒 `tum_xyz` 仅差 `< 0.4 s`；`min_num_inliers=30` 使 `tum_xyz` 建图增至 `37.37 s`、`rot 1.215°`；`sift.peak_threshold=0.009` 减少 `12.6%–13.7%` 稀疏点并升高 `tum_desk`（`1.577 cm`）与 `tum_xyz`（`0.971 cm / 1.250°`）误差；`Runner` 现行 `OMP_NUM_THREADS=4` 在 `tum_xyz` 优于 `8`（`45.34 + 3.07 s` 对 `50.01 + 4.13 s`）。未修改代码、未推送提交。[实测记录](docs/ROUND43-20261229.md)

## 2026-12-28

### 修复质量报告 `auto → shared` 分支硬编码 `RADIAL` 并记录第 42 轮密集建图 CPU 筛查

- **界面修复（已采用）**：第 34 轮为 `>= 48` 帧同镜头采集启用 `OPENCV` 共享内参后，`src/main.ts` `showQualityReport()` 仍在 `camera_mode="auto"` 自动转为 `"shared"` 时硬编码显示 `"共享 RADIAL 镜头内参完成定位"`。现于 `src/session-state.ts` 提取 `formatAutoSharedCameraNote()`，按 `report.camera_model` 动态输出 `OPENCV` / `RADIAL`（历史缺省值回退 `RADIAL`）并在自动重试分支补充求解模型；`tests/session-state.test.mjs` 新增 4 组分支断言，`npm run test:web`（`26` 项）、`npm run build`（`tsc --noEmit` + Vite `1.09 s`）、`.venv/bin/python -m pytest tests/ -q`（`410 passed, 1 skipped`）及无头 Chrome（`1280×720`、`390×844`）质量报告实测通过（`0` 运行时异常）。
- **COLMAP CPU 探针（均未采用）**：剖析 `TUM desk / xyz` 密集 `OPENCV` 建图确认 `> 83%` 时间耗在增量全局 BA，随后在 CPU 上筛查 `ba_global_ignore_redundant_points3D=True`（微省 `~1 s` 但双场景旋转中位误差同向微升 `1.091° → 1.111°`、`1.187° → 1.197°`）、`ImageSelectionMethod` `MAX_VISIBLE_POINTS_NUM/RATIO`（`rot` 升至 `1.129° / 1.145°`）、`complete_max_transitivity=2`（`tum_xyz` 建图增至 `35.72 s` 且误差略升）、`filter/merge/complete_max_reproj_error=3.0`（`tum_xyz` 增至 `38.75 s`、`0.977 cm / 1.211°`），以及离线无词表调用 `match_vocabtree`（`visual_index.cc:653` 中止）。均未接入主流程。详细数据见 [第 42 轮记录](docs/ROUND42-20261228.md)。

## 2026-12-26

### 修复 `sfm_cache.publish_snapshot` 重复全量哈希冗余与校验复用

`webscan/sfm_cache.py` 原 `publish_snapshot()` 在遍历临时快照计算全量文件 `file_sha256` 并写入 `complete.json` 后，又立即调用 `verified_snapshot(partial, key)` 将已拷贝的 `undistorted/images/*`、稀疏模型与 `scene.json` 全量重读并二次哈希。现提取共享结构校验 `_valid_snapshot_manifest()` 在写入 `complete.json` 前基于内存摘要直接完成一致性检查，并将 `file_sha256()` 简化为 `hashlib.file_digest`（同 `webscan/brush.py`）；`restore_snapshot()` 复用缓存时仍保留完整 `verified_snapshot` 逐文件大小与 SHA-256 校验。同条件 5 次微基准实测单次快照发布从 `0.0323 → 0.0190 s`（`office`, `16.24 MiB`）与 `0.0956 → 0.0647 s`（`tum_desk`, `21.71 MiB`）；新增 `tests/test_sfm_cache.py` 单次哈希计数与空场景拒收回归（`410 passed, 1 skipped`、`25` 项前端单测、构建通过），并在 `eth3d-pipes` 实测冷/热复用（`cache_publish=0.0165 s`、`restore=0.0178 s`）。[性能记录](docs/PERFORMANCE.md)

### 放弃稀疏实拍开启 `sift.estimate_affine_shape=True`

在 `< 48` 帧稀疏 `SINGLE + RADIAL` 场景（`pipes` 14 张与 `office` 26 张）实测单独开启 `sift.estimate_affine_shape=True` 接入 `1024px / 6,000 步` `brush_app_fused`：虽在 `office` 首对原图留出升 `+1.2577 dB / +0.01813 SSIM` 且 SfM 略快 `0.56–0.65 s`，但仿射椭圆回归使两场景重投影误差上升（`pipes 0.5768 → 0.6312 px`、`office 0.6954 → 0.7630 px`），导致 `pipes` 高斯数增 `+8.0%`（`74,723 → 80,712`）、GPU 慢 `+5.18 s`、原图域留出退化 **`−0.8389 dB / −0.00259 SSIM`**。未通过零退化门槛，维持默认 `estimate_affine_shape=False`。[实测记录](docs/ROUND40-20261226.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.cc)

### 放弃密集场景 `guided_matching=False + sift.max_ratio = 0.83`

继第 36–37 轮在 `0.80 / 0.85` 间的分化表现，本轮在 `caffeinate -ims` 下对 96 帧 `TUM desk` 与 `TUM xyz` 实测 `guided_matching=False + sift.max_ratio=0.83`：虽将 `TUM xyz` SfM 缩至 `35.92 s`（`−51.8%`）、留出 `+0.0592 dB / +0.00025 SSIM`，并将 `TUM desk` SfM 缩至 `25.96 s`（`−29.2%`）、Sim3 改善至 `1.492 cm / 1.041°`，但 `TUM desk` 稀疏点仍下降 `25.5%`（`16,391 → 12,211`），原图域 `pair1` PSNR 回落 `−0.1558 dB`。不予采用，维持 `guided_matching=True, max_ratio=0.80`。[实测记录](docs/ROUND39-20261226.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃在稀疏实拍保留高视差二视角三角化点（`err < 1.0/0.8 px & angle >= 8°/10°`）

在 `< 48` 帧稀疏 `SINGLE + RADIAL` 输入（`ETH3D pipes` 14 张与 `office` 26 张）测试开启 `ignore_two_view_tracks=False` 后仅保留高精度/大交会角二视角点（`<1.0 px & >=8°`、` <0.8 px & >=10°`）接入 `1024px / 6,000 步` `brush_app_fused`：虽然 `office` 原始域留出提高 `+0.8749 dB / +0.01411 SSIM` 与 `+0.1594 dB / +0.00811 SSIM`，但在 `pipes` 上仍导致高斯数增加 `+18.4%–+24.2%`（`77,700 → 91,999 / 96,538`）且原始域 PSNR 分别下降 `−0.8620 dB` 与 `−0.1139 dB`。未通过零退化门槛，维持 `ignore_two_view_tracks=True`。[实测记录](docs/ROUND38-20261226.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/sfm/incremental_triangulator.h)

## 2026-12-25

### 放弃在密集 `OPENCV` 场景关闭 `guided_matching` 并放宽 `sift.max_ratio = 0.85`

针对第 36 轮直接关闭 `guided_matching` 导致 `TUM desk` 缺失斜角稀疏点的问题，进一步测试在 `>= 48` 帧密集 `SINGLE + OPENCV` 输入采用 `guided_matching=False + sift.max_ratio=0.85` 的单次匹配方案。96 帧 `TUM desk` 与 `TUM xyz` 三对 `ABBAAB` 冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 对照显示：`TUM desk` 原图域留出 3/3 正向提升（均值 `+0.1156 dB / +0.00065 SSIM`），SfM 缩短至 `28.45 / 29.67 s`、Sim3 RMSE `1.556 → 1.523 cm`（旋转 `1.101° → 1.059°`）；`TUM xyz` 清醒 SfM 从 `69.34 → 39.89 s`（`−42.5%`）、RMSE `0.961 → 0.922 cm`、稀疏点增 `+19.7%`（`9,980 → 11,947`），父进程峰值内存均降 `77%–86%`。但 `TUM xyz` 下游原图域 3/3 配对 SSIM 均微负（`−0.00008 / −0.00257 / −0.00030`，均值 `−0.00098`、PSNR 均值 `−0.0114 dB`，受 `0.85` 弱近邻及宿主机睡眠期间 `pair2` 波动影响），未通过全场景零退化门槛，维持 `guided_matching=True, max_ratio=0.80`。[实测记录](docs/ROUND37-20261225.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃在密集单相机 `OPENCV` 场景直接关闭 `guided_matching`

针对 96 帧 `OPENCV` 序列 `match_exhaustive` 与增量建图合占 SfM 约 `82%–90%` 耗时的问题，在 `tum_desk` 与 `tum_xyz` 上执行 12 次冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 交错 `ABBAAB` 对照关闭 `guided_matching`（`< 48` 帧保持 `True` 不变）。虽将 `tum_desk` 与 `tum_xyz` 端到端分别提速 `−21.86 s`（`126.75 → 104.89 s`）与 `−38.98 s`（`143.13 → 104.15 s`），且 `tum_xyz` 原图域留出均值 `+0.0688 dB / +0.00054 SSIM`，但在 `tum_desk` 上稀疏三维点减少 `33.9%`（`16,396 → 10,841`）、Sim3 旋转中位误差升高 `+19.5%`（`1.101° → 1.316°`），下游 `1024px` 留出 **3/3** 负向（均值 `−0.1414 dB / −0.00113 SSIM`）。未通过无退化门槛，维持 `guided_matching=True`。[实测记录](docs/ROUND36-20261225.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃在稀疏多视角实拍降低 `sift.peak_threshold`（`0.0040 / 0.0045`）

基于 [`0841e6b`](https://github.com/sakorman/web-scan/commit/0841e6b) 检查 `< 48` 帧稀疏实拍（`ETH3D pipes` 14 张与 `ETH3D office` 26 张）特征召回率瓶颈：针对默认 `sift.peak_threshold = 0.00667` 每张仅提 `1,413–2,955` 个关键点的现象，分别测试 `peak_threshold = 0.0045 / 0.0040`（并先以 CPU 探针排除了 `domain_size_pooling=True` 的高重投影问题）。在 `1024px / 6,000 步` `brush_app_fused` 同条件实测中，两档阈值虽使 `pipes` / `office` 稀疏点增多至 `2,316–2,436` / `3,369–3,667`，但低对比度弱峰同时抬高重投影并导致 `office` 高斯点数膨胀 `+27.3%–+32.3%`（`74,402 → 94,708 / 98,400`）、GPU 训练变慢 `+5.19` 至 `+8.21 s`，原始域 PSNR 在 `office` 均下降（`−0.2525 dB` 与 `−0.8294 dB`），`pipes` `0.0040` SSIM 亦微跌 `−0.00266`。未通过无退化门槛，维持默认 `0.00667`。[实测记录](docs/ROUND35-20261225.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 密集单相机采集（`>= 48` 帧）自动启用 `OPENCV` 共享镜头内参

`camera_mode="shared"` 原先对所有单相机采集统一采用 `RADIAL`（强迫 `fx == fy` 且 `p1 = p2 = 0`）。虽然第 30 轮验证了在 14 张 `ETH3D pipes` 等稀疏视图上全局启用 `OPENCV` 会过拟合非方焦距，但在 96 帧连续扫拍实测中，`RADIAL` 忽略的非方像元与切向偏心误差会持续耦合进相机轨迹与重投影残差。针对该问题，在 `webscan/reconstruction.py` 的 `camera_model_for_mode(camera_mode, image_count=None)` 为 `shared` 且 `image_count >= 48` 的密集单相机采集自动启用 `OPENCV`（稀疏 `< 48` 帧仍保持 `RADIAL`，`auto` 仍保持 `SIMPLE_RADIAL`，并保留 `< 90%` 自动回退保护）。

两场景共 12 次冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 严格交错 `ABBAAB` 与 `512px` 原图域对齐留出确认：`TUM freiburg1_desk`（96 帧）Sim3 中心 RMSE 改善 **`−25.6%`**（`2.085 → 1.551 cm`，旋转 `1.204° → 1.097°`），GPU 训练提速 `-4.08 s` 使端到端微降（`127.63 → 126.71 s`），`0%` 点数膨胀（`150k`）且原图域留出 **`+0.2604 dB / +0.00411 SSIM`**（**3/3 全正**）；`TUM freiburg1_xyz`（96 帧）Sim3 中心 RMSE 改善 **`−22.4%`**（`1.237 → 0.960 cm`），旋转中位误差大幅下降 **`−51.5%`**（`2.466° → 1.195°`），原图域留出 **`+0.0849 dB / +0.00360 SSIM`**（**3/3 全正**）。通过全部 Python 单元/回归（`409 passed, 1 skipped`）、前端单测（`25 passed`）、`vite build` 及隔离 HTTP+Worker+Chrome E2E 验收。代价为密集 SfM BA 增耗 `+3.15` 至 `+4.47 s`，且稀疏 `<48` 帧因阈值保护不受影响；下一步排查稀疏实拍的 SIFT 特征召回率提升空间。[实测与截图](docs/ROUND34-20261225.md) · [COLMAP Camera Models](https://github.com/colmap/colmap/blob/3.13.0/doc/cameras.rst)

### 放弃提高增量全局 BA 触发步比 `ba_global_frames/points_ratio = 1.30`

针对 [`5a05005`](https://github.com/sakorman/web-scan/commit/5a05005) `SINGLE + RADIAL` 在探针中缩减 `tum_desk` 建图耗时约 `25%` 的 `ba_global_frames_ratio = ba_global_points_ratio = 1.30`，完成三场景 18 次冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 交错 `ABBAAB` 复核：`tum_desk` SfM 建图由 `14.26 → 10.68 s`（SfM 总耗时 `33.02 → 29.21 s`，Sim3 中心误差 `2.0961 → 2.0839 cm`），但下游留出原图像素 PSNR 在三场景均值全部回落（`tum_desk −0.0287 dB`、`pipes −0.5283 dB`、`office −0.1794 dB`），且 `pipes`/`office` 重投影升至 `0.5808 / 0.7035 px`。不满足零退化门槛，维持 COLMAP 默认 `1.10`。[实测记录](docs/ROUND33-20261225.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃在 `origin/main`（`5a05005`）微调 `--scale-loss-weight 5e-8`、`--ssim-weight 0.25` 与 `--growth-grad-threshold 3.6e-5`

直接基于干净 `origin/main`（[`5a05005`](https://github.com/sakorman/web-scan/commit/5a05005)）默认 `1024px / 6,000 步` `brush_app_fused`（Brush 0.3.0 原生默认 `4e-5 / 0.10 / 20 / 0.20`）串行筛查四项单轴候选：`--scale-loss-weight 5e-8`、`--ssim-weight 0.25 --growth-grad-threshold 4.4e-5`、`--growth-grad-threshold 3.6e-5` 与 `--lr-opac 0.007`。四组在 `tum_desk`（`−0.043` 至 `−0.337 dB`）、`pipes`（`−1.098` 至 `−2.318 dB`）与 `office`（`−0.504` 至 `−1.376 dB`）的原图像素留出 PSNR 上均劣于 `5a05005` 原生基线（`23.75 / 20.47 / 22.07 dB`）且普遍增耗，维持 `origin/main` 现有 Brush 参数。[实测记录](docs/ROUND32-20261225.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃在 `1024px` 融合精细档增加 `--scale-loss-weight 1e-7`（基于本地 WIP 参数组）

针对第 30 轮在本地扩展参数组（`3.2e-5 / 0.13 / 40 / 0.22`）筛查中使 `pipes`/`office` 分获 `+1.405 / +0.557 dB` 的 `--scale-loss-weight 1e-7`（Brush 默认 `1e-8`），在相同 `5a05005` `SINGLE + RADIAL` 三场景 SfM 上完成 18 次交错 `ABBAAB` 复核：`office` 3/3 微升（均值 `+0.0687 dB / +0.00262 SSIM`），`tum_desk` 基本持平微降（`−0.0180 dB / −0.00018 SSIM`），但 `pipes` 3/3 留出显著退化（`−1.8839 / −0.3489 / −1.0871 dB`，均值 `−1.1066 dB` / `−0.01288 SSIM`），证实此前单轮大幅收益源自基线 GPU 非确定性方差。放弃该候选。[实测记录](docs/ROUND31-20261225.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃在 `SINGLE + RADIAL` 上启用序列匹配、`OPENCV`/主点精修与 `3.2e-5 / 0.13 / 40 / 0.22` 加密超参组

基于 [`5a05005`](https://github.com/sakorman/web-scan/commit/5a05005) 继续核查 SfM 与 `1024px / 6,000 步` 融合训练：SfM 侧，在 `SINGLE + RADIAL` 下重测 `tum_desk` `sequential(overlap=20/30, loop_detection=False)` 仍丢失 `14.7%` 跨环稀疏点（`16,394 → 13,981/13,972`）并使旋转中位误差由 `1.2253°` 恶化至 `1.8307°–1.8382°`；`SINGLE + OPENCV` 虽将 `tum_desk` Sim3 误差降至 `1.5562 cm / 1.1101°`，但在 14 视角 `pipes` 过拟合非方焦距（`fx=905.5 / fy=915.2`）并使重投影升至 `0.5929 px`（`RADIAL` `0.5768 px`）；`ba_refine_principal_point=True` 则导致 `tum_desk` 旋转漂移劣化至 `1.79°–1.98°`。3DGS 侧，`origin/main`（[`5a05005`](https://github.com/sakorman/web-scan/commit/5a05005)）默认使用 Brush 0.3.0 原生超参（`4e-5 / 0.10 / 20 / 0.20`），将其与本地扩增超参组（`--growth-grad-threshold 3.2e-5 --growth-select-fraction 0.13 --lr-coeffs-sh-scale 40 --ssim-weight 0.22`）完成 18 次三场景 `ABBAAB` 对照：扩展组虽在 `pipes`/`office` 提升留出 PSNR（`+0.4882 / +0.1763 dB`），但让 `pipes`/`office` 高斯点翻倍至 `150k` 上限、训练慢 `+8.3` 至 `+22.7 s` 且在 `tum_desk` 降低 `−0.1595 dB`，两组互有取舍，维持 `origin/main` 原生默认值。[实测与截图](docs/ROUND30-20261225.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

## 2026-12-24

### 为单一固定相机采集的 `auto` 模式自动启用共享 `RADIAL` 镜头内参

`camera_mode="auto"` 原先对同镜头视频帧、相机连拍与同机定焦照片均按每帧分配独立 `SIMPLE_RADIAL`（仅靠 `1` 阶径向畸变且各自拟合焦距），导致广角实拍边缘弯曲与连续序列轨迹漂移。三场景共 18 次冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 交错 `ABBAAB` 证实，`SINGLE + RADIAL` 在 `TUM desk` 将建图由 `17.26 → 14.25 s`、96 帧 Sim3 中心 RMSE 从 `2.4397 → 2.0922 cm`（`−14.2%`，旋转 `1.3035° → 1.2174°`）、原始域留出 **3/3** 提升（均值 `+0.138 dB / +0.00254 SSIM`）；`ETH3D pipes` 原始域 `1024px` 提升 **`+2.293 dB / +0.04730 SSIM`**（`3/3`，重投影 `−31.7%`）；`ETH3D office` 提升 **`+0.589 dB / +0.02017 SSIM`**（SSIM `3/3` 全正，重投影 `−20.6%`），且 `pipes`/`office` 高斯数微降 `0.4%–1.6%`。

在 `webscan/image_metadata.py`、`webscan/api.py`、`webscan/samples.py`、`webscan/reconstruction.py`、`webscan/sfm.py`、`webscan/worker.py` 与 `src/main.ts` 接入保守判定 `resolve_camera_mode()`：仅当同尺寸且无焦距冲突的采集可由**单段视频批次、浏览器拍照流、单一相机数据集或一致的机身+焦距 EXIF** 证实时直接选用 `shared / RADIAL`（并附低于 `90%` 注册率自动回退 `auto` 与独立 SfM 缓存键）；缺少 EXIF 或来源混杂照片仍保守保持 `AUTO / SIMPLE_RADIAL`。端到端 `eth3d-pipes` 实测 `98.4 s` 完成 `14/14` 全定位与 `69,709` 高斯输出，无头 Chrome 验证质量报告展示与 `0` 运行时异常。[实测与截图](docs/ROUND29-SINGLE-RADIAL-20261224.md) · [COLMAP Camera Models](https://github.com/colmap/colmap/blob/3.13.0/doc/cameras.rst)

### 放弃在 `1024px` 融合精细档提高 `--opac-loss-weight 1e-8` 等四组超参

基于 `5f53697` 在三场景 `c2751ba` SfM 上筛查 `--ssim-weight 0.25`、`--lr-opac 0.005`、`--lr-mean 3e-5 --lr-mean-end 1.5e-6` 与 `--opac-loss-weight 1e-8`，前三者均使 `tum_desk` 降 PSNR/提耗时或令 `pipes`/`office` 点数膨胀 `+6.9%–9.6%`；而 `--opac-loss-weight 1e-8` 在首轮不增点数下取得三场景全正结果（`+0.176 / +0.472 / +0.273 dB`）。但随后 18 次三场景交错 `ABBAAB` 复核中，`tum_desk` 均值退化 `−0.1141 dB`、`office` 有 2/3 配对 SSIM 为负（`−0.00095 / −0.00295`）、`pipes` 正均值主要源于基线自身 `15.3–18.3 dB` 随机摆动且 `pair1` 回落 `−1.2231 dB`。均未通过无退化复核，维持 Brush 默认超参。[实测与截图](docs/ROUND28-20261224.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃在连续序列启用无回环 `sequential` 顺序匹配

在 96 帧连续扫拍 `TUM desk` 上，对 `webscan/reconstruction.py` 已实现但未接入主路径的 `match_images(mode="sequential", overlap=20, quadratic_overlap=True, loop_detection=False)` 执行三对交错 `ABBAAB` 端到端冷启动 SfM + `1024px / 6,000 步` `brush_app_fused` 对照。`sequential` 虽维持 `96/96` 注册、将 SfM 与端到端分别缩至 `18.69 s`（`−46.1%`）与 `107.67 s`（`−16.5%`）、且 Sim3 轨迹均值从 `2.4445 cm / 1.3168°` 降至 `2.3270 cm / 1.2197°`，但因无回环检测丢失 `14.9%` 跨回环稀疏锚点（`16,345 → 13,917`），导致首尾重访视角渲染出现轻度重影与糊边，原始域 `512px` 留出 **3/3** 配对 PSNR（`−0.228 / −0.253 / −0.457 dB`）与 SSIM（`−0.00445 / −0.00309 / −0.00309`）全部退化。不接入主路径，维持默认 `exhaustive`。[实测与截图](docs/ROUND27-20261224.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/pairing.h)

### 放弃收紧 COLMAP RANSAC/比率及 Brush 1024 融合学习率/噪声超参

围绕 `5f53697` 继续核查两项候选方向：SfM 侧实测 `sift.max_ratio=0.75` 使 `pipes` 丢视角（`14/14 → 12/14`），`ransac.max_num_trials=2000/5000` 与 `confidence=0.99` 仅缩减匹配 `0.3–0.5 s` 且在 `tum_desk`/`office` 升高建图耗时或定位误差，表明 `tum_desk` `12.7 s` 匹配瓶颈在 FLANN 近邻查询本身；`1024px / 6,000 步` `brush_app_fused` 侧筛查 `--lr-scale 0.007 --lr-scale-end 0.004`、`--lr-rotation 0.0005`、`--lr-coeffs-dc 0.003` 与 `--mean-noise-weight 80`，四组在 `tum_desk`（`−0.149` 至 `−0.410 dB`，SSIM 全负）与 `office`（`−0.210` 至 `−0.609 dB`）均劣于默认参数。全部放弃，维持现状。[实测记录](docs/ROUND26-20261224.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃修改 COLMAP 局域 BA / 特征阈值及 Brush `1024px` 融合细化/导出频率

围绕 `5f53697` 分别复核 SfM 与 `1024px / 6,000 步` `brush_app_fused` 多组候选：SfM 侧试测 `ba_global_max_num_iterations=25`、`ba_local_num_images=4`、`ba_local_max_refinements=1`、`ba_local_max_num_iterations=15`、`sift.darkness_adaptivity=True` 与 `sift.peak_threshold=0.004`，均因 `tum_desk` 建图无提速或轨迹/重投影回退未采用；`1024px` 融合侧两轮筛查 `--refine-every 200/150`、`--growth-stop-iter 5400`、`--growth-select-fraction 0.15` 与 `--mean-noise-weight 20` 均在 `pipes` 上出现 `−0.622` 至 `−1.825 dB` 退化；随后对可减少 `79%–88%` 临时 PLY 写出的 `--export-every 6000` 完成三场景 18 次交错 `ABBAAB` 实测，仅 `tum_desk` 均值快 `3.29 s`（`96.39 → 93.10 s`，但 `3/3` SSIM 微负、均值 `−0.00151`），`pipes` / `office` 仅快 `0.34 / 0.25 s` 且 `office` 均值降至 `−0.298 dB / −0.00293 SSIM`，均未通过无退化门槛。[实测与截图](docs/ROUND25-20261224.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

## 2026-12-23

### 放弃在 `1024px` 融合精细档调整 `--growth-grad-threshold 5e-5` 等四组 Brush 超参

基于 `5f53697` 已合入的 `1024px / 6,000 步` `brush_app_fused` 路径，在三场景固定 `c2751ba` SfM 上筛查 `--aux-loss-time 1.0`、`--growth-grad-threshold 5e-5`、`--lr-opac 0.02` 与 `--growth-stop-iter 4200`；随后对首轮减少 `7.3%–13.1%` 高斯且在 `office` 提升 `+0.803 dB` 的 `--growth-grad-threshold 5e-5` 完成 12 次完整 ABBA 复核。`--growth-grad-threshold 5e-5` 虽使 `tum_desk` 耗时 `98.50 → 93.87 s`、留出基本持平（`+0.017 dB / −0.00039 SSIM`），但 `pipes` 两对 ABBA 均显著退化（`−1.902 / −1.997 dB`、`−0.01111 / −0.00839 SSIM`），`office` 双对均值亦微降（`−0.107 dB / −0.00056 SSIM`）。四项候选均未采用，维持 Brush 默认超参。[实测与截图](docs/FUSED-1024-KNOBS-20261223.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃限制 SIFT 单方向特征 `max_num_orientations=1`

基于 `c2751ba` 核对将 COLMAP `extract_features` 中 `sift.max_num_orientations` 从默认 `2` 降至 `1`（另在 `tum_desk` 预检 `ExhaustivePairingOptions.block_size=100/128` 相比 `50` 仅处于测量波动范围且增加内存，未展开）。三场景各四次 ABBA 冷启动与 512px `brush_app_fused` 实测中，`max_num_orientations=1` 保持全定位并将 `tum_desk` 完整 SfM 从 `39.180` 缩至 `29.957 s`（`−23.5%`）、峰值降至 `2,011.2 MiB`，但稀疏点数减少 `11.0%–15.4%`，三场景重投影误差均上升，`tum_desk` 96 帧 Sim3 中心 RMSE 从 `2.4410` 退化至 `2.4967 cm`（旋转中位 `1.3050° → 1.3481°`）且两对 512 原始域 PSNR 均降（`−0.068 / −0.088 dB`），`office` 均值亦微降（`−0.032 dB`）。维持默认 `max_num_orientations=2`。[实测数据](docs/SIFT-ORI1-20261223.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.h)

## 2026-12-22

### 暂不在 `1600px` 档位启用 Metal 融合 RGB 损失

基于 `c2751ba` SfM 在 `1600px / 6,000 步 / 15 万上限` 原生分辨率（`1600×1067`）对 `ETH3D pipes` 与 `office` 执行四次 ABBA 串行实测（TUM `desk` 原图仅 `630×472`，`1024` 与 `1600` 训练口径相同）。`brush_app_fused` 虽将训练均速从 `482.22 / 466.16 s` 缩短至 `215.61 / 208.02 s`（**`2.24×`**）并将峰值 footprint 压低 `615–919 MiB`，`pipes` 1600px 对齐均值 `+0.194 dB / −0.00176 SSIM`，但 `office` 两对 ABBA 均退化（`pair1 −0.809 dB / −0.00551 SSIM`，`pair2 −0.363 dB / −0.00486 SSIM`），主要集中于 `DSC_0231` 白墙暗色斑块（两对分别 `−2.328 / −2.213 dB`）与 `DSC_0242` 前景（`−0.01456 / −0.01231 SSIM`）。维持 `webscan/brush.py` 仅在 `(512, 1024)` 启用融合引擎，`1600px` 保留原版 `brush_app`。[实测与截图](docs/BRUSH-FUSED-1600-20261222.md) · [上轮提交 `5f53697`](https://github.com/sakorman/web-scan/commit/5f53697)

## 2026-12-21

### 默认 1024 长边精细档启用 Metal 融合 RGB 损失

此前 [1024 融合对照](docs/BRUSH-FUSED-1024.md) 仅在各场景运行 2 组种子且单次细化随机波动拉低 `office` 2 次均值，使默认 `1024px / 6,000 步` 精细档继续停留在约 `200 s` 的原版路径。本轮在 `c2751ba` 三场景 SfM 上完成 **22 次**串行交错（`ABBAAB`，`office` 扩展至 5 对 / 10 次）`1024px / 6,000 步 / 15 万上限` 实测，核对全部导出完整 SH3 PLY 与同口径评分：
- **TUM `desk`（3 对）**：训练均值 `148.68 → 99.72 s`（**`1.49×`**，省 `49.0 s`），峰值 footprint `2,318.5 → 2,149.1 MiB`，512px 对齐留出 `−0.044 dB / −0.00002 SSIM`；
- **ETH3D `pipes`（3 对）**：训练均值 `198.55 → 100.68 s`（**`1.97×`**，省 `97.9 s`），峰值 footprint `2,123.3 → 1,917.0 MiB`，1024px 对齐留出 **`+0.577 dB / +0.00665 SSIM`**；
- **ETH3D `office`（5 对）**：训练均值 `196.45 → 94.11 s`（**`2.09×`**，省 `102.3 s`），峰值 footprint `2,285.9 → 2,183.2 MiB`，1024px 对齐留出 **`+0.142 dB / −0.00001 SSIM`**。

在 `webscan/brush.py` 将融合引擎启用条件由 `resolution == 512` 扩展至 `resolution in (512, 1024)`，并保留 `WEBSCAN_FUSED_LOSS=0` 回退开关；`1600px` 尚未完成同口径多配对验收仍沿用原版。代价是峰值 RSS 略增 `15.7–60.9 MiB`（总进程峰值 footprint 均降 `103–206 MiB`），单次运行仍存在 Brush 细化抽样随机方差。[完整 22 次实测与截图](docs/BRUSH-FUSED-1024-20261221.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486) · [SprintGS 附录 D.4](https://arxiv.org/html/2611.33796v1)

## 2026-12-18

### 放弃将子进程隔离 SIFT 提取线程从 `6` 增至 `8`

基于 `c2751ba` 核对隔离提取子进程提高至 `8` 线程（及 `10` 线程预筛：`pipes` 反慢至 `3.058 s` 且峰值 `4,836 MiB`）。三场景提取与 `6` 线程 SIFT SHA-256 仍逐字节一致；四次 ABBA 冷启动实测中，全定位保持不变，提取耗时再降 `13.2%–20.0%`（`pipes 3.252 → 2.600 s`、`office 5.318 → 4.618 s`、`tum_desk 4.004 → 3.355 s`），但完整 SfM 仅节省 `0.54–0.74 s`（`tum_desk` 仅 `−1.4%`），而 `pipes` 与 `office` 的子进程峰值 footprint 均增加约 `+955 MiB`（由 `2.93` 升至 `3.89 GiB`）。为守住 `< 3 GiB` 内存冗余，继续维持 `extract_threads()=6`。[实测数据](docs/EXTRACT-THREADS8-20261218.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.cc)

### 放弃开启增量二视角三角化 `ignore_two_view_tracks=False` 与跳过上采样层 `first_octave=0`

基于 `c2751ba` 核对两项 COLMAP 3.13.0 选项：其中 `first_octave=0` 导致稀疏场景严重掉视角（`pipes 14/14 → 8/14`、`office 26/26 → 20/26`）直接否定；`triangulation.ignore_two_view_tracks=False` 虽使三场景稀疏点数增至 `pipes 1,961→4,398`、`office 2,532→4,496`、`tum_desk 16,348→20,716`、TUM 96 帧 Sim3 RMSE 从 `2.437` 降至 `2.390 cm`，且在 `512px / 3,000 步` ABBA 提升 `6/6` 配对 SSIM（`pipes +0.0210`、`office +0.0195`、`tum_desk +0.0031`），但在同一组冷启动 ABBA SfM 接入默认 **`1024px / 6,000 步`** `brush_app` 后，高斯数大幅膨胀（`pipes +73%` 至 `137,189`、`office +51%` 至 `115,993`）、训练慢 `13.5–20.3 s`，同时 `office` 两对原始域 PSNR 均降（`−0.265 / −0.284 dB`）、`pipes` 均值由 `17.926` 降至 `17.549 dB`。综合两档表现不采用，保持默认 `ignore_two_view_tracks=True` 与 `first_octave=-1`。[完整对照与截图](docs/TWO-VIEW-TRACKS-20261218.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/sfm/incremental_triangulator.h)

### 放弃调整 Brush `--ssim-weight`、`--refine-every 50` 及 COLMAP CPU 暴力匹配

固定 Round 12 候选 SfM 在 512 长边 / 3,000 步 `brush_app_fused` 筛查四组未测参数：`--ssim-weight 0.15`、`--refine-every 50 --growth-select-fraction 0.05`（高斯数膨胀 `22%–36%` 且 `tum_desk` 慢至 `29.13 s`）与 `--lr-mean 1e-5` 均未在三场景实现稳定正向；`--ssim-weight 0.25` 虽使三场景 SSIM 提升 `+0.00292` 至 `+0.01086`，但以增加 `3.3%–6.8%` 高斯点与 `pipes / tum_desk` PSNR 微降为代价且未改善前景薄雾，不采用为默认配置。另行实测 COLMAP 3.13.0 `cpu_brute_force_matcher=True` 相比默认 FLANN 在 `pipes / office` 慢约 `7×`（`1.295 → 9.757 s`、`0.762 → 5.346 s`），`tum_desk` 慢超 `10×`，继续保留默认 FLANN。[实测与截图](docs/BRUSH-KNOBS-20261218.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

## 2026-12-17

### 采用子进程隔离 6 线程 CPU SIFT 特征提取以兼顾提速与峰值内存

基于 Round 14（SIFT `num_threads=6` 逐字节等价验证）与阶段内存探针发现的“同进程金字塔内存池与后续匹配叠加”瓶颈，在 `webscan/reconstruction.py` 新增 `extract_threads()`（上限 `min(6, max(4, os.cpu_count() or 4))`）与 `_extract_features_isolated()`，未复用同镜头特征时通过短生命周期子进程执行 CPU SIFT 提取并在退出后回收全部金字塔内存，再进入同进程匹配、增量建图与末轮精确平差。Apple M5 三场景各四次 ABBA 冷启动实测中：三场景 `keypoints` 与 `descriptors` SHA-256 与基线逐字节完全一致（`pipes da0fc76bd967`、`office 800fa43a97ed`、`TUM 0f9f61f5bf53`），提取均值分别缩短 `15.4% / 18.8% / 21.7%`，完整 SfM 均值由 `5.978 / 9.272 / 39.299 s` 降至 `5.269 / 7.914 / 37.389 s`（`−11.9% / −14.6% / −4.9%`），端到端缩短 `0.88–1.97 s`；`TUM desk` 96 帧全注册且 Sim3 轨迹误差与基线 4 位小数完全一致（`2.4410 cm / 1.3050°`），`pipes` 系统最高峰值 footprint 从 `4,180.9 MiB` 压降至 `2,925.9 MiB`（`−1,255 MiB` / `−30.0%`）。代价是冷启动新增约 `0.15–0.20 s` 子进程启动开销（已计入总耗时）与 `office` 提取瞬时峰值升至 `2,932.9 MiB`（全流程仍控制在 `2.94 GiB` 以内）。[实测与回归](docs/SUBPROC-SIFT-EXTRACT.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.cc)

### 放弃调整高阶球谐学习率尺度 `--lr-coeffs-sh-scale 40` 与跳过中间导出 `--export-every 6000`

固定 Round 12（`b08b7ee`）三场景候选 SfM，测试默认精细档（`1024px / 6,000 步` `brush_app`）降低高阶球谐学习率 `--lr-coeffs-sh-scale 40` 及仅末步导出 `--export-every 6000`。其中 `--export-every 6000` 仅省 `1.2–4.8 s` 且单轮出现 `pipes −0.00666` / `office −0.00213 SSIM` 波动；`--lr-coeffs-sh-scale 40` 虽在首轮单次筛查获得三场景正向（`pipes +2.566 dB`、`office +0.592 dB`、`tum_desk +0.086 dB`），但在完整 ABBA 复核中：**`512px / 3,000 步`（`brush_app_fused`）** `pipes` 两对 `−1.883 / +0.014 dB`（SSIM 均降）、`tum_desk` 两对均微降；**`1024px / 6,000 步`（`brush_app`）** 三场景 6 组配对 `6/6` 同时回落（`tum_desk −0.098 / −0.352 dB`、`pipes −0.086 / −1.112 dB`、`office −0.565 / −0.306 dB`，SSIM 均负），证明首轮收益属 GPU 非确定性方差。两项均未采用。[实测与截图](docs/SH40-ABBA-20261217.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 放弃放宽增量局部 BA 容差 `ba_local_function_tolerance=1e-4`

基于 Round 12（`b08b7ee`）保持 `ba_global_function_tolerance=5e-5` 与末轮精确平差收口，在 `incremental_mapping` 中单独试测 `ba_local_function_tolerance=1e-4`（默认 `0.0`）。三场景各四次 ABBA 冷启动 SfM 与 512 长边 / 3,000 步 `brush_app_fused` 实测中，全部视角均完整定位，`TUM desk` 建图均值从 `16.865` 降至 `15.554 s`、完整 SfM 仅缩 `0.79 s`（`37.648 → 36.859 s`）、Sim3 位置 RMSE `2.432 → 2.408 cm`，但 `TUM desk` 旋转中位数微增（`1.320° → 1.335°`）且两对原始域留出 PSNR 均降（`−0.343 / −0.008 dB`）；`pipes` 均值亦降 `−0.379 dB / −0.00192 SSIM`。收益微弱且不稳定，维持 `ba_local_function_tolerance=0.0`。[对照数据](docs/BA-LOCAL-TOLERANCE-20261217.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

### 复测 CPU SIFT 6 线程提取耗时与同进程峰值内存代价

基于 Round 12（`b08b7ee`）复测 `extract_features` `num_threads=6` vs `4`。预检确认 12 次提取的 SIFT 关键点与描述子 SHA-256 逐字节一致，提取耗时下降 `18.4%–22.4%`；三场景四次完整 ABBA 冷启动实测中，`pipes` / `office` / `TUM desk` 完整 SfM 均值分别由 `5.76 / 8.87 / 38.40 s` 降至 `5.25 / 7.57 / 37.17 s`（`−8.9% / −14.7% / −3.2%`），`TUM` 轨迹持平（`2.441 cm / 1.305°`），`pipes` 与 `TUM` 512 原始域 3DGS 均正向，`office` 均值 `−0.120 dB / +0.00138 SSIM`。但由于同进程后续匹配与建图保留了额外金字塔内存池，`pipes` 与 `office` 完整 SfM 峰值 footprint 分别增加 `+803 MiB`（最高 `5,127 MiB`）和 `+750 MiB`。权衡收益与统一内存预算，提取线程仍维持 `4`。[对照与截图](docs/SIFT-THREADS-20261217.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃温和提高透明度或尺度正则权重

基于 Round 12（`b08b7ee`）位姿在 512 长边 / 3,000 步 `brush_app_fused` 上筛查 `--scale-loss-weight 3e-7`、`--opac-loss-weight 1e-8` 及二者叠加，随后对 `--opac-loss-weight 1e-8` 执行三场景各四次 ABBA 复核。`TUM desk` 两对均提高（`+0.318 / +0.195 dB`、`+0.00212 / +0.00267 SSIM`），但 `pipes` 两对留出均退化（`−0.701 / −0.451 dB`、`−0.00911 / −0.00134 SSIM`），`office` 亦未稳定（`+0.004 / −0.337 dB`）。维持默认 `scale-loss-weight=1e-8` 与 `opac-loss-weight=1e-9`。[对照数据](docs/MILD-REG-20261217.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

## 2026-12-16

### 增量阶段采用 `5e-5` 全局 BA 容差并在末轮精确平差收口

针对稠密序列增量阶段多次重复触发全局 BA 占去建图约 `75%` 耗时的问题，保持 SIFT 提取 `4` 线程、匹配/建图 `8` 线程与 `guided_matching=True`，在 `incremental_mapping` 中设置 `ba_global_function_tolerance=5e-5` 加快中间全局平差早停，并在 `estimate_scene` 选定最终模型后追加单次 `pycolmap.bundle_adjustment(function_tolerance=0.0, max_num_iterations=50)` 精确收口。Apple M5 三场景各四次 ABBA 冷启动实测中：全部视角完整定位（`pipes 14/14`、`office 26/26`、`TUM desk 96/96`），`TUM desk` 完整 SfM 均值由 `45.33` 降至 `39.55 s`（`−5.78 s` / `−12.8%`，端到端由 `69.66` 降至 `64.20 s`），`office` / `pipes` 保持 `8.92 → 8.85 s` 与 `5.77 → 5.74 s`；`pipes` 焦距与基线最大差仅 `0.054 px`，`TUM` 轨迹中心 RMSE `2.438 → 2.441 cm`、旋转中位从 `1.321°` 改善至 `1.305°`。3,000 步 / 512 长边 Brush 融合训练原始域留出双轮均值在 `pipes` / `office` / `TUM desk` 分别为 `+0.420 / +0.774 / +0.136 dB`（SSIM `+0.00022 / +0.00496 / +0.00126`），峰值 RSS 无明显增长（`TUM 2,419 → 2,484 MiB`）。局限是提速主要体现在多帧序列，小场景仍受限于 CPU SIFT 提取。[实测与截图](docs/BA-TOLERANCE-POLISH.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h) · [上轮提交](https://github.com/sakorman/web-scan/commit/28e3ffe)

### 补充否定 1024 精细档原版损失零噪声两阶段热启动

接续上轮两阶段试验，改由 `512px` 原版 `brush_app`（2,000 步）接 `--lr-mean 1e-5 --mean-noise-weight 0` 的 `1024px` 微调（3,000 步）。虽然总耗时缩至 `109.17 / 110.13 / 96.58 s` 且 `office` 提升 `+0.569 dB / +0.00752 SSIM`，但 `pipes`（`−1.396 dB / −0.01989 SSIM`）与 `TUM desk`（`−0.470 dB / −0.00312 SSIM`）均退化，确认两阶段热启动路线暂不可行。[对照更新](docs/PROGRESSIVE-1024.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)

### 放弃降低全局 BA 重三角化迭代上限 `ba_global_max_refinements=2`

保持 `ba_global_function_tolerance=0.0` 与 Round 2 线程设置，仅将 `ba_global_max_refinements` 从 `5` 降至 `2`，完成三场景各四次 ABBA 冷启动与 512 原始域 3DGS 对照。`TUM desk` 完整 SfM 均值由 `44.29` 降至 `41.53 s`（`−2.76 s`）、轨迹 RMSE 持平（`2.417 cm`），但 `TUM desk` 两组 512 留出微降（`−0.057 / −0.158 dB`、`−0.00167 / −0.00131 SSIM`），`pipes` 与 `office` 无提速且 `pipes` 两组均出现留出下降（`−1.821 / −0.856 dB`、`−0.01076 / −0.01001 SSIM`）。不采用为默认值。[对照数据](docs/BA-MAX-REFINEMENTS.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

### 放弃提高 Brush 尺度正则 `--scale-loss-weight 1e-6`

在固定 Round 2 位姿（512 长边 / 3,000 步）上筛查 `--scale-loss-weight`（`1e-7`、`1e-6`、`1e-5` 对比默认 `1e-8`），随后对 `1e-6` 做三场景各四次 ABBA 复核。`office` 两对 PSNR 稳定提高（`+1.204 / +0.209 dB`），`TUM desk` 与基线持平（`+0.008 / −0.067 dB`），但 `pipes` 两对留出 SSIM 全部下降（`−0.00445 / −0.01062`），强尺度惩罚削弱了墙面与局部结构覆盖度，不采用为默认值。[对照与截图](docs/SCALE-LOSS-20261216.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)

### 验证全局 BA 早停叠加末轮精确平差

针对上轮 `pipes` 焦距漂移，在 `ba_global_function_tolerance=1e-4` 建图后增加单次 `pycolmap.bundle_adjustment(function_tolerance=0.0, max_num_iterations=50)` 做三场景 ABBA。`pipes` 焦距恢复至 `[840.3, 922.1]` 且 512 原始域留出提高 `+1.490 / +2.252 dB`；`TUM desk` 完整 SfM 从 `43.94` 降至 `37.43 s`（`−14.8%`）、旋转中位降至 `1.298°`，但中心 RMSE `2.394 → 2.424 cm`；且 `office` 两对在 `DSC_0219` 出现前景斜向拉丝致 PSNR 下降 `1.218 / 0.466 dB`（SSIM `−0.00533 / +0.00417`）。暂不接入默认，转入抑制前景条状飘浮物试验。[对照与截图](docs/BA-TOLERANCE.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

### 放弃全局调整 COLMAP 全局 BA 收敛容差 `1e-4`

在 Round 2 基线（8 线程匹配/建图、BA 门槛 10,000）基础上，仅将 `ba_global_function_tolerance` 由 `0.0` 设为 `1e-4`（局部 BA 容差保持 `0.0`），完成三场景各四次冷启动 ABBA 与 512 原始域 3DGS 对照。`TUM desk` 增量建图均值由 `23.46` 降至 `17.03 s`（完整 SfM `43.27 → 37.50 s`，节省 `5.78 s`），`TUM` 与 `office` 四组配对 PSNR/SSIM 均微增（`office +0.137 / +1.142 dB`，`TUM +0.152 / +0.078 dB`）；但 14 照 `pipes` 外围焦距偏移 `0.64–0.67 px`，两组配对均出现原始域留出退化（`−0.470 / −0.862 dB`，SSIM `−0.01095 / −0.00526`）。不采用为通用默认值。[对照数据与分析](docs/BA-TOLERANCE.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

### 放弃全局关闭 COLMAP 引导匹配

在 Round 2（8 线程匹配/建图、BA 门槛 10,000）基础上对照关闭 `guided_matching`（`True → False`）。虽然 96 帧 `TUM desk` 匹配与建图分别由 `12.59 / 24.60 s` 降至 `5.60 / 11.63 s`（完整 SfM `44.32 → 24.19 s`），但稀疏点由 `16,345` 减至 `10,828`、中心误差 `2.3963 → 2.4634 cm`；且宽基线 `pipes` 两轮均稳定性从 `14/14` 掉至 `11/14`（漏掉 `DSC_0637/0646/0647`、稀疏点 `1,961 → 909`），`office` 稀疏点也从 `2,520` 减至 `1,556`。默认继续保留 `guided_matching=True`。[对照数据与分析](docs/GUIDED-MATCHING.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 放弃 1024 精细档两阶段渐进训练

在固定 Round 2 SfM 上验证 `512px brush_app_fused` 粗训练转 Nerfstudio `ply_file_path` 热启动 `1024px brush_app`（两阶段均保持 `--eval-split-every 8` 隔离留出视角）。虽然 `prog_reset_2500_2500` 将 `pipes` / `office` 训练从 `200.08 / 197.41 s` 缩至 `90.29 / 91.24 s`（约 `2.2×`）并消除 `office DSC_0242` 前景飘浮物（`+0.886 dB / +0.00826 SSIM`），但 `pipes DSC_0642` 绿地产生整体色偏使 SSIM 微降 `0.00034`，且在 96 帧 `TUM desk` 上退化 `−0.361 dB / −0.00378 SSIM`；延长 Stage 2 至 3,000 步的 `prog_reset_2500_3000` 与 `--start-iter 3000` 续训分别在 `pipes` 退化 `−0.882 dB` 与 `−1.157 dB`。三套配置均未达到跨场景无退化标准，不接入默认流程。[对照数据与截图](docs/PROGRESSIVE-1024.md) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)

### 验证多视图深度初始化与 1024 档增密参数

在固定 Round 2 SfM 位姿上单独验证 `webscan/dense_init.py`（Depth Anything V2 Small + Huber 逆深度对齐 + `>=2` 视角 6% 深度/0.14 颜色一致性校验，排除留出视角，追加 10,000 点）及 1024 档纯参数 `grad 3e-5 + sh 40`。512 长边 / 3,000 步 ABBA 对照中，`office` 留出提升 `+0.449 / +0.643 dB`（SSIM `+0.01496 / +0.02754`），`TUM desk` 提升 `+0.316 / +0.237 dB`（SSIM `+0.00739 / +0.00950`），但 `pipes` 为 `−0.787 / +3.365 dB`，且高斯数膨大至基线的 `3.9×–4.3×`、训练导出接近翻倍。在 `6,000` 步 / `1024` 长边默认精细档上，`dense_init` 使 `office` 提升 `+0.992 dB / +0.00799 SSIM`，但 `pipes` `DSC_0642` 橙墙出现暗斑并使 SSIM 下降 `0.01336`，且触及 `150,000` 上限、总耗时增至 `227.6–230.7 s`（基线 `190.6–194.6 s`）；`grad3e5_sh40` 同样使 `pipes` SSIM 下降 `0.00834`。两项均暂不设为默认。[对照数据与截图](docs/DENSE-INIT.md) · [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

### 放弃提高全局 BA 触发比例

保持 Round 2 的 8 线程匹配/建图与 BA 多线程门槛 10,000，仅将 COLMAP `ba_global_frames_ratio` 与 `ba_global_points_ratio` 从 `1.1` 提高至 `1.2`（不裁剪三维点）。TUM desk 完整 SfM 均值由 `44.23 s` 降至 `38.31 s`，但三场景共 6 组配对的 512 原始域留出 SSIM 全部下降（`pipes` 两对 PSNR 分别下降 `0.911 / 1.315 dB`，SSIM 下降 `0.00718 / 0.01126`；`office` 下降 `0.00355 / 0.00704` SSIM），未接入默认流程，保留实验证据。[对照数据与截图](docs/BA-RATIO.md) · [COLMAP 增量管线](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

## 2026-12-15

### 扩展 COLMAP 匹配与建图线程数及 BA 多线程门槛

保持 CPU SIFT 提取为 4 线程不变，将匹配与增量建图线程数调整为 `min(8, max(4, os.cpu_count() or 4))`，并将全局 BA CPU 多线程残差门槛 `ba_min_num_residuals_for_cpu_multi_threading` 降至 10,000。Apple M5 上三场景各四次 ABBA 实拍冷启动对照中，全部照片均完整定位（pipes 14/14、office 26/26、TUM desk 96/96）；匹配耗时分别缩短 12.1%、7.7%、16.5%，完整 SfM 平均分别从 5.90 / 9.13 / 49.15 秒降至 5.77 / 8.83 / 44.53 秒（TUM desk 节省 4.63 秒、端到端缩短 4.49 秒）。TUM 96 帧运动捕捉位置 RMSE 均值由 2.422 降至 2.394 cm，3,000 步 / 512 长边 Brush 融合训练的原始域留出均值在 pipes / office / desk 分别变化 +0.327 / −0.063 / +0.187 dB（SSIM +0.00181 / +0.00002 / +0.00275），未见画质退化。代价是匹配阶段峰值 memory footprint 在 pipes / office / desk 分别增加约 449 / 69 / 549 MiB，且小场景 SIFT 提取仍占 64%–71%。[实测、截图与配置](docs/SFM-MATCH-MAP-THREADS.md) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0) · [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)

### 放弃全局 BA 冗余点裁剪

在增量映射中启用 COLMAP 3.13.0 `ba_global_ignore_redundant_points3D=True` 并配合 BA 多线程门槛 10,000，完成三场景各四次 ABBA 实拍对照与 3,000 步 / 512 长边 Brush 训练。TUM desk 完整 SfM 从 47.77 降至 40.48 秒，但 office 两组原始域留出 PSNR 分别下降 0.495 dB 与 1.784 dB（SSIM −0.00169 / −0.01236），独立内参焦距下界由 792–796 px 偏低至 782–783 px，pipes 完整 SfM 均值反由 5.96 增至 6.32 秒。未接入默认流程，保留实验证据。[对照数据与截图](docs/BA-PRUNE.md) · [COLMAP 增量选项](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)

## 2026-12-09

### 桌面末端补拍对照

固定相机和初始点后，补 7 张让末帧提高 2.16 dB，13 个留出机位平均下降 0.088 dB。改为只补最近 1 张，末帧提高 2.34 dB，平均提高 0.242 dB，模型增加约 106 KB。仅 6 个机位提高，暂缓调整默认采集策略，下一步换种子复测。[实测和截图](docs/DESK-TAIL.md) · [CoMapGS](https://youngkyoonjang.github.io/projects/comapgs/) · [COLMAP](https://github.com/colmap/colmap/tree/3.13.0) · [上轮提交](https://github.com/sakorman/web-scan/commit/b0abf3799ae8e9caedb49028cbb4c158b1e70f20)

## 2026-12-08

### 定位桌面序列误差最大的机位

13 个留出机位中，末帧在两种分裂方案、两个种子的第 1,000 和 6,000 步均排末位，最终平均 19.50 dB，较早的 COLMAP 位姿对照也在该帧得分最低。复用既有重建，无新增训练。单序列的共见轨迹数与最终 PSNR 秩相关为 0.47，保留逐机位诊断，下一步验证末帧以后的补拍覆盖。[逐图结果和方法](docs/DENSE-FIRST-SCALE.md#逐机位误差和训练视角覆盖) · [CoMapGS](https://youngkyoonjang.github.io/projects/comapgs/) · [对应重建](https://github.com/sakorman/web-scan/commit/10e9817)

### 在 13 个留出机位验证首次分裂尺度

TUM desk 两次 6,000 步回放在分裂后继承 Adam。保留父高斯尺度使第 1,000 步平均 PSNR 提高 0.179、0.147 dB，最终差值为 +0.046、−0.013 dB，两次均只有 6/13 个机位提高。每次双分支实验约 4.3 分钟，覆盖一段室内序列，放弃统一保留原尺度。下一步检查后续增密的逐机位误差。[分数、成本与截图](docs/DENSE-FIRST-SCALE.md) · [增密研究](https://arxiv.org/abs/2404.06109) · [上次尺度实验](https://github.com/sakorman/web-scan/commit/9f37d45)

### 分裂后的即时画质与后续 99 步

固定同一批高斯的位置，分别保留分裂前的尺度或不透明度。仅保留原尺度时，pipes、office 的即时留出 PSNR 分别提高 0.884、0.239 dB，继续训练 99 步后变为 +0.174、−0.108 dB。八次回放的四个分支均重置 Adam，放弃统一修改分裂规则。下一步在密集场景中保留优化器状态并扩大留出覆盖。[逐视角实测、成本与截图](docs/SPLIT-ATTRIBUTES.md) · [增密研究](https://arxiv.org/abs/2404.06109) · [偏移对照](https://github.com/sakorman/web-scan/commit/21ae2f4)

## 2026-12-07

### 分裂位置偏移减半的多视角对照

M5 上八次实拍回放，每次固定同一批父高斯，只改变分裂偏移。减半后 pipes 的平均留出 PSNR 提高 0.301 dB，office 下降 0.030 dB，放弃统一减半。实验需额外保存中心坐标，仅测首次细化后的即时画质。零偏移仍有波动，下一步分开测尺度和不透明度调整。[报告、补丁与逐视角结果](docs/SPLIT-OFFSET.md) · [3DGS](https://arxiv.org/abs/2308.04079) · [上轮回放](https://github.com/sakorman/web-scan/commit/59baebb)

### 定位 1024 训练首次细化时的画质波动

固定起始 SH3 模型与真实训练视角顺序，在 M5 上回放八次。首次细化前后，四次运行的平均留出 PSNR 极差在 pipes 从 0.00027 dB 扩至 1.4643 dB，在 office 从 0.00126 dB 扩至 0.21210 dB。同一引擎重复也有差异。回放只覆盖 101 步，包含额外导出与评分。下一步锁定同一批父高斯及其偏移，分开检查采样与分裂。[数据、程序与截图](docs/FUSED-REPLAY.md) · [SprintGS](https://arxiv.org/abs/2611.33796) · [1024 训练对照](https://github.com/sakorman/web-scan/commit/9d1aecf)

### 1024 精细档的融合损失验收

Apple M5 串行完成 12 次 6,000 步实拍训练。融合后 pipes 从 208.19 秒降至 96.32 秒，但留出 PSNR 降低 0.681 dB。office 从 204.95 秒降至 97.07 秒，留出 SSIM 降低 0.00832。两组均超出画质容差，1024 精细档保留原版损失。三组进程峰值 footprint 平均减少 86–187 MiB。新增固定图像梯度核对，19 张留出图的最大相对 L2 误差为 0.0072%。下一步对齐同一浮点模型在首次增点前后的更新。[报告与截图](docs/BRUSH-FUSED-1024.md) · [SprintGS](https://arxiv.org/html/2611.33796v1) · [512 档实现](https://github.com/sakorman/web-scan/commit/30413ef)

### Metal 融合 RGB 损失

在 Brush 中按图块计算 L1、SSIM 和图像梯度。Apple M5 上以两个种子完成 12 次从头训练，3,000 步含评估导出，pipes、office、desk 的平均耗时分别从 23.37、24.75、36.20 秒降至 10.34、11.40、21.45 秒。三组平均留出画质通过验收，office 平均 PSNR 降低 0.126 dB。安装融合引擎后启用 512 长边档；局部导数需要额外缓冲，下一步测 1024 长边和峰值内存。[实测、构建与截图](docs/BRUSH-FUSED-LOSS.md) · [SprintGS](https://arxiv.org/html/2611.33796v1) · [上一轮实现](https://github.com/sakorman/web-scan/commit/9d52cee)

## 2026-12-01

### M5 反向光栅化按行读取像素

重写 Brush 反向光栅化的线程像素分配，三个数值参考用例通过。两轮同模型 500 步更新中，pipes、office、desk 平均用时分别减少 1.44%、2.16%、0.35%，desk 两次方向相反，保留实验补丁。另对不透明度学习率做 12 次从头重建，调高后 office 与 pipes 的留出画质均下降，放弃该参数。下一步测融合损失和图像梯度的读写成本。[结果、补丁与漫游截图](docs/BRUSH-BACKWARD-ROWS.md) · [项目基线](https://github.com/sakorman/web-scan/commit/164a46f) · [SprintGS](https://arxiv.org/abs/2611.33796v1)

### Apple M5 的一秒短训练画质

在两段各 97 张的 TUM 桌面实拍上复用位姿，Brush 经 Metal 训练 16 步、评估并导出 SH3 用时 0.83–1.00 秒。留出 PSNR 仅 7.97–9.24 dB，键盘和显示器边缘难辨，放弃将 16 步用于成品或首屏模型。下一步测试带颜色和几何约束的初始化。[实测与同视角截图](docs/TUM-DENSE-RGB.md#apple-m5-短训练) · [4000 步基线提交](https://github.com/sakorman/web-scan/commit/fd4d44e) · [LoCoSplat 论文](https://arxiv.org/abs/2610.04351)

### 连续桌面照片密集取样改善留出画质

同一拍摄区间从 25 张增至 97 张，COLMAP 位姿下四张共同留出照片的平均 PSNR 在 xyz、desk 分别提高 1.67、2.57 dB，SSIM 也提高。自研位姿在两段均定位 97/97 张，13 个留出视角的画质仍低于 COLMAP。模型点数和训练照片数随采样变化，每段只覆盖约六秒。下一步拆分相机与初始点云的影响。[实测、模型大小与漫游对照](docs/TUM-DENSE-RGB.md) · [位姿实验提交](https://github.com/sakorman/web-scan/commit/a30b3a6)

## 2026-11-30

### 从质量报告打开原片

点击报告中的照片编号或按 Enter 可打开原片，检查细节、翻看相邻照片，再返回同一份历史报告。返回后保留滚动位置和键盘焦点。无法对应原片的旧文件名仍按文字显示。[浏览器测试记录](docs/QA.md#从历史质量报告复查原片) · [问题 4](https://github.com/sakorman/web-scan/issues/4)

### 项目列表与照片细节查看

已完成项目在卡片和侧栏显示高斯数与完成时分。从采集详情返回后，键盘焦点回到原卡片。照片支持双击或点「实际大小」检查边缘，再次操作回到适应窗口。桌面 Chrome 复测了同名项目、第 2 页返回与 2400×1600 原图拖动，另在 390 像素宽视口检查了尺寸切换。[浏览器测试记录](docs/QA.md#项目辨认键盘返回与照片原始尺寸)

### 三组实拍模型完成同起点漫游转向对照

六份已有模型从首张照片做相同拖动。实验位姿下，desk 键位模糊，office 窗框横档难辨，pipes 下部管件与前景混在一起。COLMAP 位姿模型保留了更多轮廓。此次只检查原地转向，后续优先验证初始化，再检查移动时的遮挡。[漫游截图与方法](docs/ORDERED-RGB-POSE.md#漫游转向对照) · [实验提交](https://github.com/sakorman/web-scan/commit/13829d6)

### 纯照片 Metal 位姿可训练 3DGS，轨迹精度仍低于 COLMAP

加入独立单目求姿入口。启用跨帧描述子恢复后，desk、office、pipes 分别定位 24/96、17/26、6/14 张，同内参 COLMAP 三组全部定位。desk 共同 24 张的位置误差为 28.73 厘米，COLMAP 为 2.20 厘米。三组各训练两份模型，实验路线的留出 SSIM 均较低。保留为离线实验，下一步验证两视图初始化的方向和跨片段重定位。[实测、截图与复现](docs/ORDERED-RGB-POSE.md) · [纯照片基线提交](https://github.com/sakorman/web-scan/commit/ac57b9a) · [全局 SfM 论文](https://arxiv.org/abs/2407.20219v2)

## 2026-11-27

### 四份模型完成同起点拖动漫游对照

全量 SIFT 与局部补算的 office 模型都保留窗框轮廓，桌边与椅背仍有重影。pipes 的竖管和阀门可辨，补算模型在阀门附近出现细长斜线。每份模型从首张照片做一次相同转向。继续采用全量 SIFT。[漫游与六张留出照片评分](docs/SIFT-OCTAVE.md#按匹配内点选择细尺度补算照片) · [实拍模型提交](https://github.com/sakorman/web-scan/commit/e1ea2e4)

### 照片预导入约占两组实拍定位时间的 1%

office 两次导入合计 0.182 秒，完整 SfM 用时 13.581 秒；pipes 单次导入 0.061 秒，完整 SfM 用时 5.836 秒。按序导入可稳定照片 ID，保留现有流程。下一步缩小 CPU 特征提取的计时范围。[分阶段实测](docs/SIFT-OCTAVE.md#照片导入耗时) · [上一轮实拍提交](https://github.com/sakorman/web-scan/commit/ac57b9a)

### 固定相机和初始点数后，最远点选样的画质收益未能重复

两组 ETH3D 场景各做四次独立训练。最远点相对随机子集的 PSNR 差值在 office 为 +0.22、−0.06 dB，在 pipes 为 +1.36、−1.00 dB。默认流程继续使用原有稀疏点，下一步检查照片解码的重复开销。[固定相机对照、八份模型与截图](docs/SIFT-OCTAVE.md#固定相机和点数比较三维选点) · [分区诊断提交](https://github.com/sakorman/web-scan/commit/efe658b)

### 分区轨迹数无法充分解释补算后的画质损失

将六张共有留出照片划为 96 格，41 格的支持轨迹持平或增加，其中 26 格的 PSNR 仍下降。分区误差汇总复现全部整图评分。暂不按轨迹数量决定局部补算，下一步固定相机检查种子布局。[分区方法与数据](docs/SIFT-OCTAVE.md#留出照片内的稀疏轨迹覆盖) · [实拍模型提交](https://github.com/sakorman/web-scan/commit/e1ea2e4)

### 局部补算找回全部相机，六张留出照片中五张画质下降

office 补算 8/26 张、pipes 补算 13/14 张，分别找回 5 和 6 个视角。计入粗定位后，端到端用时分别从 18.23 降到 14.44 秒、从 13.04 增到 15.53 秒。相同留出照片上的平均 PSNR 分别下降 1.13 和 1.60 dB。保留全量细尺度提取，下一步核对图像分区的稀疏点覆盖。[实拍数据与对照图](docs/SIFT-OCTAVE.md#按匹配内点选择细尺度补算照片) · [基线提交](https://github.com/sakorman/web-scan/commit/455e79a) · [视图图采样研究](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Long-Tail_Internet_Photo_Reconstruction_CVPR_2026_paper.pdf)

### 跳过 SIFT 首层放大会损失定位覆盖

office 提取从 6.30 降到 1.55 秒，定位从 26 张降到 21 张；pipes 从 3.73 降到 0.97 秒，定位从 14 张降到 8 张。三张共有留出照片的 PSNR 均下降 1.10–2.08 dB。继续使用默认起始倍频程，下一步检查缺失照片的匹配支持。[四次实拍与同视角评分](docs/SIFT-OCTAVE.md) · [线程基线提交](https://github.com/sakorman/web-scan/commit/5314eac) · [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/3.13.0)

### 首轮 SIFT 六线程缩短提取时间，峰值内存增加约 960 MiB

office 和 pipes 上的特征、描述子逐字节一致，六线程提取分别用 5.04–5.06 秒和 3.06–3.09 秒。两组实拍均全部定位，但进程内存峰值从约 1.95 GiB 增至 2.89 GiB，默认采用四线程。两组留出画质变化方向不同，下一步单独检验首层采样尺度。[计时、内存与四次重建](docs/SIFT-THREADS.md) · [前次匹配优化](https://github.com/sakorman/web-scan/commit/6443aba) · [COLMAP 参考实现](https://github.com/colmap/colmap/tree/3.13.0)

### 同镜头重试复用原始匹配，重新估计几何

照片 ID 与名称完全一致时，纯照片重试可跳过已完成的描述子匹配。office 的 325 对、pipes 的 91 对照片几何表与重新计算逐字节一致，匹配阶段两场景均缩短。office 从重试至导出由 9.83 降到 9.69 秒，pipes 由 8.98 变为 9.06 秒。pipes 四线程位姿有波动，单线程复核三次相同。下一步定位首次提取的时间开销。[等价性、四份模型与截图](docs/RETRY-FEATURES.md#复用原始特征匹配) · [先前重试提交](https://github.com/sakorman/web-scan/commit/d6079c8) · [COLMAP 匹配表](https://colmap.github.io/database.html)

### 规则网格缩短限额深度选点时间

相同的 2,612 个点预算下，将最远点的候选限制到 16 像素网格，68 帧 CPU 选点中位耗时从 657.2 降到 13.2 毫秒。12 张留出图的两轮 PSNR 分别低 0.155、0.084 dB，导入后的完成时间有波动。保留为离线限额选点方案，继续检查预算与画质的关系。[四次重建和六轮计时](docs/ARKITSCENES.md#在-16-像素网格上选择相同数量的深度点) · [覆盖基线](https://github.com/sakorman/web-scan/commit/ab976f4) · [设备数据论文](https://arxiv.org/abs/2111.08897)

### 相同深度点预算下，扩大像素覆盖提高了留出画质

ARKitScenes 固定 68 帧各自的点数，共 2,612 个初始点。与在特征像素取深度相比，分散采样的两轮留出 PSNR 提高 1.22、0.99 dB，每轮 10/12 张改善。输入准备从 0.16 秒增至 0.78 秒，细节仍模糊。单场景有深度，现有规则网格方案另行对比。[配置与实测](docs/ARKITSCENES.md#相同点数与深度来源改变源像素分布) · [两视图实验](https://github.com/sakorman/web-scan/commit/f45c1a2) · [数据论文](https://arxiv.org/abs/2111.08897)

### 固定像素后单独校正初始点距离未提高画质

在 ARKitScenes 的 2,913 个相同特征位置上，沿源相机射线校正了 2,865 个初始点，耗时 0.17 秒。两轮各 12 张留出照片的 PSNR 分别下降 0.15、0.20 dB，同一设置重跑波动 0.25–0.30 dB。保留现有深度初始化，下一步单独检验像素覆盖。[配置与四组实测](docs/ARKITSCENES.md#固定特征位置后替换深度) · [等点数基线](https://github.com/sakorman/web-scan/commit/02f2667) · [数据论文](https://arxiv.org/abs/2111.08897)

### 第三视图校验三角点未改善两组 ETH3D 留出画质

在相同照片、相机和初始点数下，第三张训练照片的光流校验额外用了 0.04–0.09 秒。office 与 pipes 的留出 PSNR 分别下降 0.82、0.75 dB。ARKit 的 1,697 个共同深度像素中位误差约为 3 厘米，第 90 百分位略升。每种配置一次，放弃将此方法设为默认，继续检查点的位置与覆盖。[六次重建及同视角截图](docs/THIRD-VIEW.md) · [两视图基线提交](https://github.com/sakorman/web-scan/commit/02f2667) · [多视图精化论文](https://arxiv.org/abs/2108.08291)

### 等点数比较无深度三角化和设备深度初始化

ARKitScenes 实拍的 84 张训练图在已有位姿下用 0.50 秒生成 2,913 个三角点。两组固定点数、相机和留出画幅，三角化模型为 16.27 dB，深度模型为 17.62 dB。能在不读取深度文件时重建，画质仍低 1.35 dB，每组一次。保留为离线实验，下一步检验多帧匹配与低纹理覆盖。[配置和逐帧报告](docs/ARKITSCENES.md#固定位姿去掉输入深度) · [设备实拍基线](https://github.com/sakorman/web-scan/commit/9477f6b) · [COLMAP 已知位姿流程](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses)

### 96 帧 ARKitScenes 采集可直接训练完整 SH3

修复 Brush 0.3 读取较小 JPEG 时中止的问题。96 帧实拍中有 16 张触发，临时训练副本共增加 28,247 字节，像素和冻结原图保真。使用数据集已有轨迹与训练视角深度，4.83 秒完成本地归档到模型及下载校验，12 张留出图为 18.53 dB / 0.709 SSIM；同照片纯 RGB 基线只定位 20 张，未完成重建。计时不含设备采集和上游求姿，单场景仍有细节模糊。下一步验证缺少深度时的初始点。[实测与复现](docs/ARKITSCENES.md) · [导入功能](https://github.com/sakorman/web-scan/commit/a01d2c4) · [数据论文](https://arxiv.org/abs/2111.08897)

### 已知相机与初始点可直接导入工作台

新增本地 COLMAP 格式采集导入。office、pipes、RGB-D xyz 的 26、14、96 张实拍照片均进入正式训练与下载流程，从导入到生成 SH3 模型分别为 8.04、7.97、10.17 秒，上游求姿另计。保留原 JPEG 与稀疏文件字节，代价是本机需要保留冻结副本；只有轨迹的采集还需初始化三维点。下一步验证真实设备轨迹的尺度与点初始化。[命令、画质与同视角图](docs/POSED-IMPORT.md) · [上轮对照](https://github.com/sakorman/web-scan/commit/2b752e0) · [COLMAP 格式](https://colmap.github.io/format.html)

### 固定 RGB-D 位姿后单独校正彩照会降低画质

在 desk 与 xyz 各训练两份模型。位姿和初始点完全相同，仅在训练端套用 Freiburg 1 彩色镜头标定，两序列的原图留出 PSNR 分别下降 1.08 和 1.23 dB，24 张均下降。保留原有输入方式，后处理方案仅保留为复现实验。两组都使用配准深度，每个配置训练一次，求姿阶段沿用缓存。下一步验证带已知位姿的数据如何直接进入重建流程。[测试与对照图](docs/RGBD-COLOR-CAMERA.md) · [基线提交](https://github.com/sakorman/web-scan/commit/5a43b3a) · [TUM 相机标定](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

### 固定深度采样后检验 COLMAP 外参

同一批 96 张实拍照片上，固定 12,604 个训练深度像素，交叉比较两套训练外参与两套初始几何。保留 RGB-D 默认针孔相机时，RGB-D 外参比直接移植 COLMAP 外参高 0.95–1.09 dB。四次训练导出各用 9.45–9.70 秒。放弃单独移植外参，下一步验证相机成像模型。当前结果限于一条轨迹、每组一次。[实测、截图与复现](docs/RGBD-EXTRINSICS.md) · [基线提交](https://github.com/sakorman/web-scan/commit/0e09dad) · [TUM 标定说明](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

### 用独立平移序列复测快速位姿

新增 TUM 官方归档的实拍重建入口。xyz 的 96 张全部定位，95 张有可评分的运动捕捉参考。保持 desk 参数后，跨帧精化用 2.55 秒完成求姿，位置 RMSE 从 5.42 降到 1.91 厘米。相同有效像素上仍落后纯照片 COLMAP 1.32 dB，每种方法只训练一次。采用离线测量入口，下一步核验外参与初始化对画质差距的影响。[轨迹、耗时与同视角图](docs/RGBD-XYZ.md) · [基线](https://github.com/sakorman/web-scan/commit/e672f33) · [TUM 官方数据](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

### 用跨帧匹配校正 RGB-D 位姿漂移

96 帧 TUM desk 的 69 对跨帧候选中有 33 对通过几何验证。全序列位置 RMSE 从 3.81 降到 2.51 厘米；加约 1.51 秒精化，完整求姿 2.60 秒。两组反序训练的同视角 PSNR 提升 1.52、1.55 dB。保留离线精化，盒面小字仍模糊，长轨迹开销尚未测量。下一步在独立序列验证。[实测与复现](docs/RGBD-POSE-GRAPH.md) · [基线](https://github.com/sakorman/web-scan/commit/6edee2d) · [相关研究](https://arxiv.org/abs/2506.00970)

### RGB-D 弱跟踪时用 SIFT 重新定位

TUM desk 的双向光流注册 94/96 张，加入 SIFT 后约 1 秒注册 96/96 张。对同一批 94 张，位置均方根误差由 12.40 降至 3.79 厘米；四次 Metal 重建中，两组相同留出视角的 PSNR 提高 0.95–1.00 dB。深度归档读取另需约 2 秒。保留离线 RGB-D 路线，纯照片沿用 COLMAP。单场景仍有明显纹理模糊，下一步测试跨帧精化。[实测、同视角图与复现](docs/RGBD-ODOMETRY.md) · [基线提交](https://github.com/sakorman/web-scan/commit/d6079c8) · [RGB-D 重定位研究](https://arxiv.org/abs/2506.00970)

### 同镜头重试复用同一批照片的 SIFT

触发内参回退时按照片名复制本次已提取的关键点和描述子，再用新相机做几何验证。office 固定映射种子的同镜头阶段由 8.28 降至 2.02 秒，26 张全部定位，六张数据库表及相机解一致。完整冷启动中触发回退的两次求姿由 20.58–21.06 降到 13.93–15.76 秒。未触发回退的任务没有这项收益。保留正式路径，增加一次短暂的数据库复制；office 两组模型的留出 PSNR 差值在复训后变号，画质波动仍待追踪。下一步用独立轨迹真值检验快速求姿。[实测与配置](docs/RETRY-FEATURES.md) · [基线](https://github.com/sakorman/web-scan/commit/ee48f8a) · [COLMAP 数据库格式](https://colmap.github.io/database.html)

### 双边网格降低轨迹色差，pipes 留出图的分区色偏上升

实现基于训练照片对应点的局部校色。八次 Metal 重建中，office / pipes 保留轨迹的 RGB 误差下降 10.3% / 12.4%，但 pipes 留出图的分区色偏两次分别上升 32.8% / 8.5%，因此保留离线实验。准备训练图额外耗时约 3.4–6.7 秒，每个场景只有两组对照。下一步验证训练时逐视角外观补偿对原色留出图的影响。[实测、截图与复现](docs/BILATERAL-COLOR.md) · [基线提交](https://github.com/sakorman/web-scan/commit/a797f8c) · [双边网格论文与实现](https://bilarfpro.github.io/) · [WildAnySplat](https://arxiv.org/abs/2611.31023v1)

### 定位重复重建中持续失真的像素

新增同视角离线误差掩码。office 第 25 张预选的 791 个像素占四格面积的 7.27%，在新实拍重建中占四格 RGB 平方误差的 45.33%。纸边与桌面物件轮廓最明显，第 54 格缺少可核验的稀疏点。保留局部诊断，现有证据不足以选择增密位置。office / pipes 离线评分分别约 2.37 / 1.12 秒，各只新增一次默认训练。下一步核对第 45 格纸边在训练视角中的可见范围。[实测、截图与复现](docs/PIXEL-RECURRENCE.md) · [基线](https://github.com/sakorman/web-scan/commit/285c687) · [QuantileGS](https://arxiv.org/abs/2611.21253v1) · [FastGS 实现](https://github.com/fastgs/FastGS/blob/97910adf0214080e715111052d7679fa27c36ff9/utils/fast_utils.py)

## 2026-11-26

### 旋转学习率减半后，office 局部误差仍会升高

用历史重建预选高误差区域，再做八次实拍训练。旋转学习率从 0.001 降至 0.0005 后，pipes、office 两次配对的整图 PSNR 平均提高 0.72、1.12 dB，office 第一组预选区域的 MSE 却上升 30.7%。保留默认 0.001。复用位姿的单次重建耗时 22.61–24.04 秒，每场景仅两组配对。下一步回查 office 第 25 张两次局部误差均上升的四格。[实测、同视角图与复现](docs/ROTATION-RATE.md) · [基线提交](https://github.com/sakorman/web-scan/commit/268b4c6) · [GC-GS](https://arxiv.org/abs/2611.28111v1) · [Brush 实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs)

## 2026-11-25

### 对齐稀疏轨迹与留出渲染误差

三个实拍场景各比较三份模型。18 个留出视角中，无轨迹分区的 RGB 误差仅在 6 个视角持续较高，另 12 个持续较低。保留离线诊断，放弃按空格直接增密。成对评分与分组耗时约 0.7–3.8 秒。pipes 同配置从 19.56 降至 17.59 dB，额外复测为 18.54 dB，训练波动仍待解释。359 项后端测试、18 项前端测试、类型检查、构建和浏览器漫游通过。下一步核验重复出现高误差的边缘。[报告与对照图](docs/SUPPORT-ERROR.md) · [基线](https://github.com/sakorman/web-scan/commit/d9666ee) · [GaussFlaw](https://arxiv.org/abs/2611.02767v1) · [FastGS 实现](https://github.com/fastgs/FastGS/blob/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f/utils/fast_utils.py)

## 2026-11-24

### 实测低纹理区域的跨照片覆盖

新增离线分区诊断。三个场景的 18 个留出视角中，低纹理格都更少得到至少两张训练照片支持。96 张 RGB 的 TUM desk 在低纹理组覆盖 99/192 格，高纹理组覆盖 183/192 格。保留该指标，暂缓整墙校色。分区计算合计约 0.11 秒；单格有样本仍不能说明整格几何可靠。三次串行重建、六模型浏览器检查、357 项后端与 18 项前端测试、类型检查和构建通过。下轮检查无样本格的同视角渲染误差。[数据与截图](docs/TEXTURE-SUPPORT.md) · [基线](https://github.com/sakorman/web-scan/commit/08e5053) · [纹理分区论文](https://doi.org/10.3390/electronics15051137) · [COLMAP 参考实现](https://github.com/colmap/colmap/blob/60c5ce07c14bff99e49885bcee503aa2a6a4c65c/src/colmap/feature/sift.cc)

## 2026-11-23

### 颜色审计保留重复轨迹中的独立观测

将整条排除改为只排除重复照片组，保持每轨迹、每训练照片对单次计数，恢复 pipes / office 的 19 / 76 条颜色诊断轨迹；不采样留出颜色、不改变重建输入。office 第 9 张覆盖从 88 增至 95 条，右半墙面仍无样本，暂不采用曝光补偿。两次新实拍重建的审计与基线一致，349 项后端、18 项前端、类型检查、构建及四模型浏览器检查通过；新 pipes PSNR 低 0.55 dB，训练波动未解决。代价是额外观测明细与照片数组内存，不作画质或提速结论；下一步在密集实拍中核验墙面对应覆盖。[报告与截图](docs/TRACK-OBSERVATIONS.md) · [基线](https://github.com/sakorman/web-scan/commit/8786fd3) · [近期初始化论文](https://doi.org/10.3390/ai7110490) · [COLMAP 观测粒度](https://github.com/colmap/colmap/blob/137f21680c79d3f2fffbb1d11deb367162aa6f83/src/colmap/sfm/observation_manager.cc)

## 2026-11-22

### 定位重复关联来源，放弃整条初始化删点

核验确认 pipes / office 的 21 / 88 条重复照片关联已存在于原始 SfM，去畸变与缓存没有新增。新增独立筛选与读回复现工具，八次串行实拍对照中 pipes 平均 PSNR 仅 +0.05 dB，office −0.18 dB、SSIM −0.0102，未通过预设筛查，不接入默认流程。348 项后端、18 项前端、类型检查、构建及八模型浏览器检查通过。代价为额外模型副本和八次训练，未测冷启动或内存收益；内部点顺序与训练波动仍限制因果判断。下一步核验特征间距、残差及跨视角支撑，避免一概删点。[报告、数据与截图](docs/TRACK-FILTER.md) · [基线](https://github.com/sakorman/web-scan/commit/e31a7c9) · [初始化研究](https://arxiv.org/abs/2603.20714v4) · [近期几何初始化论文](https://doi.org/10.3390/ai7110490) · [Brush 参考实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-dataset/src/formats/colmap.rs)

## 2026-11-21

### 核验训练照片的对应颜色与覆盖范围

新增稀疏轨迹颜色审计，排除留出颜色和重复照片关联；首次因重复关联中止后改为整条排除，pipes / office 分别拒绝 21 / 88 条。office 第 9 张右半墙面没有合格轨迹，现有统计不足以支持全图曝光补偿，保留诊断、暂不校色。两次新实拍重建完成，但 office 平均 PSNR 比基线低 1.47 dB，训练波动未解决；339 项后端、18 项前端、类型检查、构建及浏览器检查通过。代价为额外 CPU 审计和照片数组内存，无画质或提速收益；下一步核验重复关联在去畸变前后的来源。[报告、数据与截图](docs/TRACK-COLOR.md) · [基线](https://github.com/sakorman/web-scan/commit/520b723) · [MCSplat](https://arxiv.org/abs/2610.25345v1) · [COLMAP 近期实现](https://github.com/colmap/colmap/blob/c1b5a967736c5d4790a1d5fa5e948b33e1523de4/src/colmap/scene/reconstruction.cc)

## 2026-11-20

### 区分区域色偏与剩余画面误差

分区评分新增有符号 RGB 均值、常量色偏及中心化 MSE，八份实拍模型的 24 张留出图原 PSNR / SSIM 和分区 MSE 完全一致。office 墙面视角的整图色偏占比为 2.90%–34.32%，固定 4×4 分区为 51.12%–69.45%；保留诊断，暂不采用整图统一偏移，不能据此认定曝光或几何成因。两次新重建、328 项后端、18 项前端、类型检查、构建及浏览器检查通过。代价是额外残差数组与离线计算；没有训练画质收益，下一步核验训练照片中同一表面的跨视角亮度。[报告、数据与截图](docs/PHOTOMETRIC-BIAS.md) · [基线](https://github.com/sakorman/web-scan/commit/1129749) · [EvenSplat](https://arxiv.org/abs/2610.01876v1) · [3DGS 曝光实现](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d)

## 2026-11-19

### 把重复训练波动纳入画质评测

新增离线重复汇总，严格核对输入、相机、引擎、种子和配置，保留逐次与逐视角 PSNR / SSIM。六次同配置实拍重建中，office 三次平均 PSNR 极差 1.5621 dB；pipes 整图仅 0.1887 dB，第 9 张却达 0.9413 dB。采用统计工具，不改训练参数，也不能据此认定上轮下降已解决。325 项后端、18 项前端、类型检查、构建及六模型浏览器检查通过，148 次健康与历史检查正常。代价是额外读盘评分及重复训练；三样本范围不作验收阈值，下一步核验 office 墙面的亮度与结构误差。[报告、数据与截图](docs/REPEATABILITY.md) · [基线](https://github.com/sakorman/web-scan/commit/c5d55af) · [DART-3DGS](https://doi.org/10.3390/jimaging12100483) · [Brush 重复性讨论](https://github.com/ArthurBrussee/brush/issues/525)

## 2026-11-18

### 事务结束后立即释放数据库连接

独立读取测试确认连接会等待垃圾回收：200 次读取后，正常 / 暂停回收时残留 109 / 401 个文件描述符，统一事务关闭后均为 0，保留提交与回滚语义。采用此修复，但此前服务无法打开数据库的根因仍未确认。五次实拍重建完成，123 次健康及历史检查正常；pipes 两次评分低于本轮基线，未作画质或提速结论。309 项后端、18 项前端、类型检查、构建与四模型浏览器验证通过。代价是可能增加重开文件与 WAL 收尾开销，长期吞吐未测；下一步复查训练波动并观察长期服务。[报告、数据与截图](docs/CONNECTION-LIFETIME.md) · [基线](https://github.com/sakorman/web-scan/commit/297aefc) · [Python 连接约定](https://docs.python.org/3.12/library/sqlite3.html#how-to-use-the-connection-context-manager) · [BoundedGS](https://arxiv.org/abs/2610.34233v1) · [Brush 近期实现](https://github.com/ArthurBrussee/brush/pull/556)

## 2026-11-17

### 长训练未支持修改 SH 默认参数

把上一轮慢学习率对照扩展到 10000 步，八次真实训练均为相同的 15 万高斯与完整 SH3。office 平均 PSNR -0.2242 dB，超过预设容差；pipes 均值 +0.2418 dB，但两次一降一升，局部反光改善不代表整图稳定提升。未采用除数 40 为通用默认值，保留除数 20；离线脚本新增步数参数。每次训练导出约 132–138 秒，未作提速结论。305 项后端、18 项前端、构建与浏览器验证通过。旧服务数据库访问失效，确认空闲后重启恢复，历史数量一致，50 次检查正常，根因待查。下一步复查 office 第 9 张墙面视角两次稳定退化。[详细报告与截图](docs/SH-LONG-LEARNING.md) · [基线](https://github.com/sakorman/web-scan/commit/efbca68) · [DropAnSH-GS](https://arxiv.org/abs/2602.20933v1) · [UGOD](https://arxiv.org/abs/2609.39089v1) · [Brush 实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs#L244-L250)

## 2026-11-16

### 反光区域找到可继续验证的 SH 参数

固定照片、相机、步数和分辨率，将高阶 SH 学习率减半，完成八次串行实拍训练。pipes 两次均改善，平均 PSNR +0.9392 dB、SSIM +0.01247，预选反光区 MSE 降低 43.81%；office 平均 +0.1151 dB / +0.00132，结构指标变化较小。保留实验候选，默认参数不变；pipes 平均多 139.5 个高斯、32,922 字节，不作提速或几何修复结论。305 项后端、18 项前端、类型检查、构建和四模型浏览器检查通过；临时验证页 favicon 404 已修复。下一步验证长训练日程，之后再决定是否更改默认值。[实测与复现](docs/SH-SLOW-LEARNING.md) · [基线](https://github.com/sakorman/web-scan/commit/967ec39) · [DropAnSH-GS](https://arxiv.org/abs/2602.20933v1) · [RGS](https://github.com/xiaobiaodu/RGS/tree/c9ca8eb21b4d780f6d0902996c76858cb71228ca)

## 2026-11-15

### 区分局部缺少轨迹与已有多视角观测

新增离线分区轨迹核验，排除留出照片的观测贡献。pipes 第 9 张左下只有 8 个二维特征、0 条合格轨迹；office 选区有 70 条轨迹，不能把高误差一律归因为视角不足。首次同进程评分因 OpenMP 冲突中止，改用独立评分进程；分析每任务约 1–2 秒。新双场景重建与 305 项后端、18 项前端及构建通过。保留诊断，不改增点策略；下一步区分反光地面与已有观测区域的细节损失。[实测与截图](docs/HOLDOUT-SUPPORT.md) · [基线](https://github.com/sakorman/web-scan/commit/47b3cae) · [遮挡研究](https://arxiv.org/abs/2610.27108v1) · [COLMAP 轨迹](https://github.com/colmap/colmap/blob/137f21680c79d3f2fffbb1d11deb367162aa6f83/src/colmap/scene/track.h)

## 2026-11-14

### 在留出照片上定位反复出现的误差

离线评分可选 4×4 分区，不改变原有 PSNR / SSIM。对齐三份历史模型与一次新训练后，6 张留出照片中有 5 张的原高误差区仍排在前两名。pipes 均值回升 0.38 dB，但第 9 张在四次重建中始终最差，下一步查其左下区域的视角覆盖。代价为每图额外计算并记录分区 MSE；不能据此判定几何误差或画质改善。[实测和截图](docs/HOLDOUT-GRID.md) · [基线](https://github.com/sakorman/web-scan/commit/af57afd) · [实拍评测论文](https://doi.org/10.3390/s26185754) · [NeRFBaselines](https://github.com/nerfbaselines/nerfbaselines/tree/cde53bda36e65985ca15c79957725a9054fb55b4)

## 2026-11-13

### 空闲重建队列不再等待数据库写锁

临时库持有写锁 31 秒时，服务的 50 毫秒定时器原先等了 31.057 秒，现在为 0.052 秒。队列有任务才尝试领取，锁忙时留到下轮，取消的任务不会被重新启动；长期持锁仍会延后开工。ETH3D 两组实拍均完成，pipes 同视角 PSNR 比前次低 0.78 dB，未改训练器，单次差值不作因果结论。下次若持续下降再做多次配对。[实测与截图](docs/QUEUE-LOCK.md) · [基线提交](https://github.com/sakorman/web-scan/commit/9f89684) · [NodeODM](https://github.com/OpenDroneMap/NodeODM/blob/d45bc41b0c7a51e7f3796035f3bc238e9e01d0a2/libs/TaskManager.js#L194-L231) · [系统综述](https://arxiv.org/abs/2610.17513v1)

## 2026-11-12

### 健康检查不再漏报历史记录故障

发现健康接口返回 200、历史列表却返回 500；正常重启后恢复，历史记录数量一致，访问失效根因仍待确认。新增数据库只读探测与后台队列存活检查，失败返回 503，不创建替代空库。两组 ETH3D 真实队列重建完成，49 次运行中检查正常，294 项后端、18 项前端及构建通过。代价为每次健康请求多一次连接和三条短查询；它不保证全库完整或训练成功，也不自行重启任务。[报告与局限](docs/SERVICE-READINESS.md) · [基线](https://github.com/sakorman/web-scan/commit/48518c7) · [Viser 参考](https://github.com/viser-project/viser/tree/448ca33ec61cec37876d29e48872dcd0ea112e5a) · [近期系统综述](https://arxiv.org/abs/2610.17513v1)

## 2026-11-11

### 分块转换降低模型导出内存

兼容 splat 改为每批 32,768 个高斯，两份历史实拍模型的转换进程峰值内存中位数下降 22.04% / 20.36%，PLY 与 splat 逐字节一致。两组新 ETH3D 重建也通过旧版转换对照，284 项后端、18 项前端及构建通过。保留分块方案；完整 PLY 仍占内存，不作训练提速或画质改善结论，后续仅在有更大模型需求时评估流式读取。[实测报告](docs/SPLAT-CHUNKS.md) · [基线提交](https://github.com/sakorman/web-scan/commit/8cb69d3) · [Brush 内存优化](https://github.com/ArthurBrussee/brush/pull/325) · [近期系统综述](https://arxiv.org/abs/2610.17513v1)

## 2026-11-10

### 将反向深度核验从 1 个目标扩到 10 个

新增 9 个 TUM 目标的传感器核验：共享源图范围 / 独立目标范围的平均相对误差为 4.917% / 4.926%，上轮单个视角的改善没有推广到新增目标的均值。复用预测，CPU 核验用时 3.40 秒；两组纯 RGB Metal 控制重建均完整定位。保留逐视角范围做离线核验，不改训练；下一步在另一序列预先固定图对后再测。[报告、数据与截图](docs/GMDEPTH-TARGETS.md) · [上轮基线](https://github.com/sakorman/web-scan/commit/f8fc12f) · [IDESplat 论文](https://arxiv.org/abs/2601.03824) · [UniMatch 参考实现](https://github.com/autonomousvision/unimatch/tree/943a99006950ab6c84ea72a72beb147fdd03c19a)

## 2026-11-09

### 查明双向深度差异来自搜索范围

- 13 个实拍图对中，UniMatch 内置正向与冻结基线逐元素相同；内置与独立反向最大相对差为 190.33%，仅对齐近远界后降至 0.000435% 以下。保留逐视角估计范围，不用这一差值判断置信度。唯一有传感器参考的目标图上，共用 / 独立范围 AbsRel 为 19.53% / 17.57%；下一步需要更多目标视角。
- 推理与传感器评分拆为独立进程，解决 OpenMP 冲突。两次纯 RGB Metal 控制重建完整定位（pipes 14/14、office 26/26）。未将深度注入训练，也无等质量提速结论。[报告、数据与截图](docs/GMDEPTH-BIDIR.md) · [上轮基线](https://github.com/sakorman/web-scan/commit/356b0f4) · [UniMatch 实现](https://github.com/autonomousvision/unimatch/blob/943a99006950ab6c84ea72a72beb147fdd03c19a/unimatch/matching.py#L214-L218) · [Confidence matters](https://arxiv.org/abs/2608.06117)

## 2026-11-08

### 双向深度筛出低误差子集，仍不接入训练

- 新增固定图对的正 / 反向 GMDepth 重投影审计，校验照片、SfM、相机、上游源码和权重摘要；pipes / office / TUM 双向支持率为 57.33% / 10.96% / 60.94%。TUM 传感器检查格上，支持区域 GMDepth 平均误差 4.28%，单目 4.49%；全区仍为 7.35% 对 5.66%，被拒区域为 13.28% 对 9.46%，因此只保留风险筛查，不补点、不改损失。
- 反向 13 图对 MPS 推理完成，新增 9 项回归覆盖反向位姿、双向分类、浮点归约、摘要篡改和缺测统计。首次严格比较因 JSON 浮点归约顺序差异中止，改为明确容忍 `1e-12` 后冻结指标逐项复现；失败日志保留。
- 依据 [GVGS](https://arxiv.org/abs/2601.20331v3)、[Confidence matters](https://arxiv.org/abs/2608.06117) 和 [UniMatch](https://github.com/autonomousvision/unimatch/tree/943a990)，结论仅支持置信度筛查假设，下一步需独立深度真值或可见性标注。[报告与图](docs/GMDEPTH-CYCLE.md) · [逐场景摘要](docs/benchmarks/gmdepth-cycle.json) · [前轮基线](https://github.com/sakorman/web-scan/commit/0f21129)

## 2026-11-07

### 双视图深度在 MPS 跑通，暂不用于补点

- 新增 UniMatch 离线相机适配与检查：固定 SfM 位姿、训练图对和逆深度范围，正确处理去畸变、缩放与半像素坐标。13 个实拍图对在 MPS 完成，首组与 CPU 最大相对差约 0.000393%。TUM 相同检查像素的平均误差为双视图 7.35%、单目 5.66%，7/11 视角退化，放弃直接接入初始化。
- pipes / office 各完成新的 3,000 步、512 像素串行 Brush 控制重建，14/14、26/26 定位；完整 SH3、相机与留出身份通过。265 项后端、18 项前端、类型检查和构建通过。控制任务首次读取历史配置失败已修复并保留记录。
- 代价与局限：额外权重 18.8 MB；MPS 首次前向约 2.64 秒，后续 11 个 TUM 图对合计约 1.29 秒，不作冷热或训练提速结论。仅验证本机双视图路径，无画质收益；下一步先检查遮挡和配对可靠性。[报告与截图](docs/GMDEPTH.md) · [实测记录](docs/benchmarks/gmdepth.json) · [基点提交](https://github.com/sakorman/web-scan/commit/c67c550) · [UniMatch 作者实现](https://github.com/autonomousvision/unimatch/tree/943a99006950ab6c84ea72a72beb147fdd03c19a) · [DepthSplat](https://github.com/cvg/depthsplat) · [StereoSplat 论文](https://arxiv.org/abs/2610.35902v1)

## 2026-11-06

### 修正深度重投影的核验条件

- 更正上轮推断：5% 轴向深度支持不能与 1% 三维距离分组直接比较，且旧传感器计数混入尺度拟合格、未要求同一组三张支持照片。恢复来源视角、两两视差、往返检查与独立检查格；TUM 1% 正序旧计数仍为 1,054，但同组可测仅 175 组，三维与稀疏点距离核验后为 7 组，逆序为 5 组。继续不补点，不把高通过数作为网格漏检证据。
- 补齐输入身份链和逐组掩码，三场景六种冻结分组均复现旧计数，原图、相机和完整 SH3 通过核验。新增 14 项回归；262 项后端、18 项前端、类型检查和构建通过。CPU 核验 pipes / office / TUM 约 0.542 / 0.665 / 1.094 秒；规则不同，不作提速对照，本轮无新训练或画质收益。
- 局限与下一步：缺测、位姿误差和代表顺序仍限制可验证范围；先准备真正多视图深度的本机对照，不依据这批测量调阈值或挑点训练。[报告与图示](docs/DEPTH-REPROJECTION-AUDIT.md) · [逐次记录](docs/benchmarks/depth-reprojection-audit.json) · [基点提交](https://github.com/sakorman/web-scan/commit/3142c6b) · [StereoGS v2](https://arxiv.org/abs/2606.30545v2) · [作者重投影实现](https://github.com/StringerYwh00/StereoGS/blob/2238f559ce6da2c8f9b0e98110eedc7e53ea952b/submodules/mvs_modules/fusion.py) · [COLMAP 3.13.0](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/mvs/fusion.cc)

## 2026-11-05

### 用原生深度图重投影补查候选支持

2026-11-06 更正：下列旧计数可复现，但“结果说明网格门槛偏保守”的推断已撤回；旧版未隔离传感器拟合格，也未完整校验身份链。新增的两项测试仅覆盖数组形状、正深度和容差。[更正依据](docs/DEPTH-REPROJECTION-AUDIT.md)

- 针对离散网格可能漏掉真实支撑的问题，新增原生坐标重投影审计：固定分组代表投影到完整深度图，检查其他照片的轴向深度一致性；TUM 另用独立 RGB-D 深度做事后核验。1% 正序下，office / pipes / TUM 分别有 4,043/4,047、4,580/4,580、1,184/1,184 组获得至少两个其他视图的 5% 原生支持；TUM 其中 1,054 组还有至少两个传感器支持。结果说明网格门槛偏保守，但单目深度仍不是几何真值，暂不融合补点。
- 复用固定实拍模型与预测，输入为 office 26/26（22/4）、pipes 14/14（12/2）、TUM 96/96（84/12）；重投影 CPU 耗时约 7.01 / 3.56 / 2.47 秒，无新训练、无 PSNR/SSIM 或漫游收益。新增身份、投影支持和容差回归；248 项后端、18 项前端、类型检查与构建通过。[方法与逐场景结果](docs/DEPTH-REPROJECTION.md) · [DepthSplat 论文](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_DepthSplat_Connecting_Gaussian_Splatting_and_Depth_CVPR_2025_paper.html) · [DepthSplat 实现](https://github.com/cvg/depthsplat) · [ConfidentSplat](https://arxiv.org/abs/2509.16863) · [基点提交](https://github.com/sakorman/web-scan/commit/eeddc1b)
- 局限与下一步：重投影支持仍依赖同一单目深度先验，TUM 受时间、遮挡、传感器缺测和尺度误差影响；先在有独立真值的小样本上做初始化前后对照，未通过前不修改默认 SfM 或 Brush 流程。

## 2026-11-04

### 深度候选去重后仍缺少稳定的多图几何

- 新增空间分组与照片来源诊断。同图多个像素只算一个来源，拒绝传递合并；1% 半径下，TUM 2,734 个候选约为 1,200 组，正 / 逆序仅 29 / 35 组有三个足够分离的拍摄来源，完整传感器核验仅 1 / 0 组通过。放弃直接融合补点，保留诊断工具。
- 复核 office、pipes 与 TUM 实拍重建，原距离统计、照片和完整 SH3 摘要不变。246 项后端、18 项前端、类型检查和构建通过；本轮无新训练、无画质收益。六组 CPU 分组每场景共约 0.36–4.74 秒，未测峰值内存。
- 局限与下一步：离散网格和严格候选门槛可能漏掉真实支撑；先在完整深度图上重投影核验小规模融合，不按点数调参。[报告与图示](docs/DEPTH-GROUPS.md) · [逐组汇总](docs/benchmarks/depth-groups.json) · [基点提交](https://github.com/sakorman/web-scan/commit/dfaddfd) · [StereoGS 论文](https://arxiv.org/abs/2606.30545v2) · [COLMAP 融合与来源记录](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/mvs/fusion.cc)

## 2026-11-03

### 深度支持与已有稀疏点的互补覆盖

- 新增离线距离检查。1% 半径下，pipes / office 有 13,977 / 9,032 个采样位置远离同图观测和全场景稀疏点，且无前方冲突；没有独立深度测量，不当作新增点数。
- TUM 2,734 个此类位置中，891 个通过同尺度传感器位置核验，占全部检查位置 0.84%；其中 772 个集中在三张照片。采用诊断，暂不直接补点，下一步先查空间去重与独立视角支撑。
- 新 TUM 纯 RGB 重建 96/96 定位，71,730 个完整 SH3 高斯；三个半径的逐图计数复现，12 张留出 22.9490 dB / 0.83870 SSIM。CPU 诊断每场景约 0.30–0.90 秒；238 项后端、18 项前端、类型检查和构建通过。无训练提速或画质收益结论。[报告与图示](docs/DEPTH-OVERLAP.md) · [逐图数据](docs/benchmarks/depth-overlap.json) · [基点提交](https://github.com/sakorman/web-scan/commit/fce617c) · [Initialize to Generalize](https://arxiv.org/abs/2510.17479) · [StereoGS](https://github.com/StringerYwh00/StereoGS)

## 2026-11-02

### 跨视图支持得到传感器验证

- 进展：新增原始 RADIAL 相机的离线支持核验。TUM 11 个视角的保留区域误差均下降，逐视图平均 AbsRel 从全区域 5.66% 到支持区域 2.33%，但只保留 7.37% 检查位置；采用诊断工具，仍不补点。深度数值未改变，不算整图或重建质量提升。
- 取舍：再排除前方冲突后平均误差为 2.09%、覆盖仅 5.52%，照片 0041 误差反升；放弃严格筛选必然更准的假设。约 27% 位置传感器缺测，下一步先查与已有稀疏点的互补覆盖。
- 验证与成本：ETH3D office / pipes 统计及掩码数组完全兼容；新 TUM 缓存位姿任务 96/96、3000 步 / 512 像素、71,516 个完整 SH3 高斯，12 张留出为 23.0566 dB / 0.83827 SSIM。234 项后端、18 项前端、类型检查、构建和双模型拖动漫游通过；CPU 掩码 / 评分约 0.653 / 0.042 秒，未测峰值内存。训练无算法变更，单次分数波动不作收益结论。旧服务探测异常经空闲重启恢复，根因待查。[报告与截图](docs/DEPTH-SUPPORT.md) · [逐次数据](docs/benchmarks/depth-support.json) · [基点提交](https://github.com/sakorman/web-scan/commit/35cbdd0) · [In Depth We Trust](https://arxiv.org/abs/2604.05715) · [COLMAP 相机](https://colmap.github.io/cameras.html)

## 2026-11-01

### 用传感器深度核验相对先验

- 进展：新增离线传感器核验，TUM 预选 12 张训练照片中 11 张在 20 ms 内匹配深度；只用拟合格求一个全场景尺度，在检查格的逐视图平均相对误差为 5.66%，常量对照为 22.84%。采用核验工具，仍不补点。
- 验证：新 TUM 纯 RGB 任务 96/96 定位，3000 步 / 512 像素，71,756 个完整 SH3 高斯；12 张留出 RGB 为 22.8859 dB / 0.83931 SSIM。复核 ETH3D 固定基准、原图和完整模型；221 项后端、18 项前端、类型检查和构建通过，同相机与深度误差图已保存。
- 代价与局限：11 张 MPS 推理约 1.70 秒，CPU 核验约 0.11–0.12 秒，未测峰值内存。26.97% 检查位置缺测，一张时间差 382 ms 的照片被排除；准备阶段的缺测中断和 JSON 布尔类型失败均保留记录并修复。传感器辅助尺度不等于纯照片米制精度，也不是训练提速或画质提升。下一步核验跨视图掩码与传感器误差。[报告](docs/SENSOR-DEPTH.md) · [逐图数据](docs/benchmarks/depth-sensor.json) · [基点提交](https://github.com/sakorman/web-scan/commit/b3e9251) · [TUM 格式](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) · [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) · [DOC-GS](https://arxiv.org/abs/2604.06739)

### 深度跨视图支撑与冲突诊断

- 改进：新增离线重投影检查，区分视野外、疑似遮挡、前方深度冲突、往返失败与低视差；要求另外两张训练照片提供支持。pipes / office 单图筛查后仅 10.75% / 8.78% 采样位置通过，采用诊断工具，继续放弃直接补点。
- 证据：office 两票通过的位置仍有 66.23% 与其他视角冲突，单图对齐或少数视图一致都不能证明密集几何可信。两次新 SfM 和 3000 步 / 512 像素 Metal 基线完整定位 14/14、26/26，完整 SH3 与源图校验通过；211 项后端、18 项前端、类型检查和构建通过，图示和逐视图数据已保存。
- 代价与下一步：282 个有序视图对的 CPU 检查约 1.05 秒，未测峰值内存，不是训练或画质提升。采样位置未融合、不能当作新增点数；疑似遮挡也可能源于预测误差。下一步先以独立深度真值或真正的多视图深度验证，再考虑补点。[详细报告](docs/DEPTH-CONSISTENCY.md) · [逐对数据](docs/benchmarks/depth-consistency.json) · [基点提交](https://github.com/sakorman/web-scan/commit/7ad863f) · [COLMAP 融合实现](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/mvs/fusion.cc) · [In Depth We Trust](https://arxiv.org/abs/2604.05715) · [StereoGS](https://arxiv.org/abs/2606.30545v2)

### 单目深度对齐筛查（暂不补点）

- 进展：Depth Anything V2 Small 在本机 MPS 跑通；新增离线工具，将相对预测对齐到 SfM 相机轴向深度，并用固定图像区域分别拟合、检查。34 张训练图仅 23 张通过预设门槛，暂不采用直接补点，默认重建不变。
- 证据：pipes 7/12、office 16/22 通过；9 张局部误差超线，2 张空间锚点不足。office 一张墙面图仅有 3 个检查观测，另一张图虽中位误差 4.28%，p90 仍达 39.18%。两场景另完成新 SfM 与 3000 步 / 512 像素 Metal 基线，14/14、26/26 全部定位；200 项后端、18 项前端、类型检查和构建通过，保存同视角基线图和深度诊断图。
- 代价与边界：模型加载至 34 张结果保存共 5.64 秒，约 99 MB 权重与 232 MB 浮点预测留在本地；内存只记录分配快照，未测峰值，未验证端到端提速。只验证稀疏 SfM 支撑，不能证明无纹理墙面几何；下一步先检查多视图一致性和遮挡，再决定补点对照。[详细报告](docs/DEPTH-PRIOR.md) · [逐图数据](docs/benchmarks/depth-prior.json) · [基点提交](https://github.com/sakorman/web-scan/commit/b8d1d52) · [Depth Anything V2 论文](https://arxiv.org/abs/2406.09414v2) · [官方代码](https://github.com/DepthAnything/Depth-Anything-V2/tree/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf) · [TWINGS 研究方向](https://arxiv.org/abs/2605.22069v3)

## 2026-10-31

### 仿射 DSP 组合筛查（未采用）

- 结论：在 DSP 基线上仅开启仿射形状估计，office 两次 SSIM 均下降，平均 -0.004850；pipes 两次升降方向相反，未形成稳定收益。未通过门槛，不改默认 SIFT，也不继续增加同组参数筛查。
- 验证：8 次新 SfM 与串行 Metal 重建，14 / 14、26 / 26 全部定位，固定 3000 步 / 512 像素 / 15 万高斯预算；相同原图网格评分、完整 SH3、相机与源图摘要通过。新增离线局部支撑分析，office 照片 9 虽从 130 增到 144 个观测，仍只占 4×4 网格中的 7 格。193 项后端、18 项前端、类型检查、构建和四模型漫游通过。
- 代价与下一步：两场景总计平均多约 0.85 秒，低纹理支撑仍集中；留出图参与 SfM，未测峰值内存。后续先验证深度/多视图初始化的运行条件、许可及坐标兼容性。TWINGS 官方实现使用 CUDA 与学习先验，本轮仅审阅，未宣称 Metal 复现。[完整报告与截图](docs/AFFINE-DSP.md) · [逐次数据](docs/benchmarks/affine-dsp.json) · [基点提交](https://github.com/sakorman/web-scan/commit/0372f6c) · [COLMAP 建议](https://colmap.github.io/faq.html#increase-number-of-matches-sparse-3d-points) · [TWINGS 论文](https://arxiv.org/abs/2605.22069v3) · [官方实现](https://github.com/sandokim/TWINGS-official/tree/1585e8933516a6abadf6383346e887746e1128e4)

### DSP-SIFT 特征对照（不改默认）

- 结论：只开启描述区域尺度汇合，pipes 两次原始域留出均值都提升，平均 +1.099518 dB / +0.017373 SSIM；office 的 SSIM 两次下降，平均 -0.003199，未通过跨场景门槛，不启用为默认。
- 验证：两场景、两变体各重复两次，共 8 次新 SfM 与串行 Metal 重建；全部 14 / 14、26 / 26 定位，固定 3000 步 / 512 像素 / 15 万高斯预算。原图摘要、相机、完整 SH3 与留出集合有效，评分统一到原图 512×341 网格。193 项后端、18 项前端、类型检查、构建和四模型漫游检查通过。
- 代价与局限：内点与稀疏点增多，但有效图像对减少、重投影误差升高；pipes 总计平均增加 1.15 秒，两场景模型均增大。留出照片参与 SfM，仿射形状估计未开启，不代表完整 DSP/仿射组合。下一步复查 office 局部匹配与覆盖。近期 AV1 匹配论文的作者代码链接返回 404，未接入或复现。[报告、截图与复现](docs/DSP-SIFT.md) · [逐次数据](docs/benchmarks/dsp-sift.json) · [基线提交](https://github.com/sakorman/web-scan/commit/5c16597) · [DSP-SIFT 论文](https://arxiv.org/abs/1412.8556) · [COLMAP 实现](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.cc) · [近期初始化研究](https://arxiv.org/abs/2605.14629)

### 复用离线评分的参考统计量

- CI 复核：首次 Ubuntu 运行的亮部公式测试失败，暴露 Float32 二阶矩相减的跨平台误差。改为与同后端冻结旧公式严格相等，并保留有纹理图的独立双精度校验；未放宽新旧成绩兼容要求或修改生产计算。[初次 CI](https://github.com/sakorman/web-scan/actions/runs/41179540032) · [实现提交](https://github.com/sakorman/web-scan/commit/00f5f22)
- 改进：共同网格对照只计算一次参考照片的 SSIM 均值与方差，再评测两个模型；保持原卷积和评分定义，每个视角结束后释放引用。四组固定模型各交错重复三次，完整 CPU 评分中位耗时减少 15.4%–20.7%，采用此实现。
- 验证：12 张历史留出图和两次新 Metal 重建的 6 张留出图，PSNR / SSIM 与旧实现逐项完全一致；新模型完整 SH3、相机和文件摘要有效。新增 5 项回归，全量 193 项后端、18 项前端、类型检查及构建通过。
- 取舍与限制：先试的分离卷积偏差 `7.39e-6` 超过预设 `5e-6` 容差，放弃并归档。最终收益仅限离线评分，不代表训练、画质或端到端提速；评分峰值内存未测。后续按实际评分规模再决定扩展，不改历史成绩。[详细报告与截图](docs/REFERENCE-METRICS.md) · [逐次数据](docs/benchmarks/reference-metrics.json) · [基线提交](https://github.com/sakorman/web-scan/commit/9129eed) · [SSIM 论文与定义](https://www.cns.nyu.edu/~lcv/ssim/) · [参考项目](https://github.com/VainF/pytorch-msssim)

### 初始点三角化视差筛查（未采用）

- 结论：初始点最大三角化角提高到 3° 后，office 两次 PSNR / SSIM 均下降，均值差为 -0.515582 dB / -0.007452；pipes 无稳定收益，生产代码和默认设置不变。
- 验证：冻结照片、相机和 3,000 步 / 512 像素配置，完成两场景各两组串行 Metal 对照，共 8 次。稀疏模型关联、源文件摘要、完整 SH3 和留出身份有效；188 项后端、18 项前端、类型检查及构建通过。同视角与浏览器漫游仍见模糊、漂浮细线和覆盖不足。
- 代价与限制：pipes / office 删去 0.80% / 6.77% 初始点，office 平均少 6.83% 高斯但损失质量，不称为优化收益；复用 SfM，未测端到端与训练内存。Pi-GS 官方仓库尚无训练实现，未接入。下一步优先补充覆盖证据或验证可用的几何约束，停止无依据的全局阈值筛查。[详细报告与截图](docs/ANGLE-INITIALIZATION.md) · [逐次数据](docs/benchmarks/angle-initialization.json) · [实验补丁](docs/benchmarks/angle-initialization.patch) · [基线提交](https://github.com/sakorman/web-scan/commit/34b8b31) · [COLMAP 角度规则](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/sfm/incremental_mapper.h) · [Pi-GS 论文](https://arxiv.org/abs/2602.03327) · [官方仓库](https://github.com/Mango0000/Pi-GS)

### 缩短训练结束等待

- 改进：将进度循环的固定一秒睡眠改为可随子进程退出返回的等待，保留进度更新、取消和超时处理。18 次受控进程对照中，三组退出检测延迟中位数由 880 / 570 / 273 ms 降至 18 / 51 / 10 ms，采用此实现。
- 验证：pipes / office 各完成一组 3,000 步、512 像素串行 Metal 重建；完整 SH3、相机和留出身份通过，同一原始输出经基线转换后 PLY / splat 逐字节一致。188 项后端、18 项前端、类型检查及构建通过，同视角图与逐次分数已保留。
- 代价与限制：带超时等待增加进程检查频率，未测 CPU / 能耗；独立训练候选分数较低，不能据此宣称画质或训练速度提升，收益只限结束等待。下一步训练参数实验仍需重复对照，历史轮询耗时不追溯修改。[详细记录](docs/COMPLETION-WAIT.md) · [数据](docs/benchmarks/completion-wait.json) · [基线提交](https://github.com/sakorman/web-scan/commit/3611df6) · [Python 进程等待](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen.wait) · [Brush](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0)

### 初始点最短轨迹筛查（未采用）

- 结论：只保留至少三次观测的 SfM 初始点后，pipes / office 平均少 26.89% / 19.47% 高斯，但 office 两次 SSIM 均下降，均值差为 -0.006004；最后一个留出视角 PSNR 分别下降 1.32 / 2.62 dB。pipes 的 SSIM 收益也不稳定，不采用为默认规则。
- 验证：冻结相机、照片与训练设置，两场景各做两组 3,000 步 / 512 像素串行 Metal 对照，共 8 次。完整 SH3、稀疏图关联、相机和留出身份检查通过；同视角截图和浏览器拖动漫游仍见细线漂浮、桌面模糊与前景黑区。183 项后端、18 项前端、类型检查和构建通过。
- 代价与限制：候选删去 32.43% / 25.95% 初始点，减少体积同时损失部分视角质量；复用已准备 SfM，未测端到端和训练内存，不宣称等质量提速。下一步先验证三角化角度与低覆盖区域，避免仅凭次数删点。[详细报告与截图](docs/TRACK-INITIALIZATION.md) · [逐次数据](docs/benchmarks/track-initialization.json) · [实验补丁](docs/benchmarks/track-initialization.patch) · [基线提交](https://github.com/sakorman/web-scan/commit/16d5a15) · [初始化研究](https://arxiv.org/abs/2510.17479) · [官方参考实现](https://github.com/zss171999645/ItG-GS) · [COLMAP 格式](https://colmap.github.io/format.html)

## 2026-10-30

### PLY 数值校验减少重复扫描

- 改进：按连续小块校验模型数值，替代逐字段反复扫描交错数据；保留完整 SH3、字段映射与异常拒绝规则，临时布尔数组限制为 1 MiB。两组大模型各三次交错对照，转换耗时中位数从 97.312 / 65.909 ms 降至 51.922 / 40.863 ms，12 次文件逐字节一致，采用此实现。
- 验证：新增 10 项异常记录与附加字段回归；183 项后端、18 项前端、类型检查和构建通过。pipes / office 各完成 3,000 步实拍 Metal 重建，14 / 14、26 / 26 定位；同源原始 PLY 经新旧转换后完全一致，下载及 Range 检查通过。
- 代价与限制：仍完整读入模型，峰值内存基本不变；省下约 25–45 毫秒不能写作训练或端到端同比提速。下一步优先验证训练与采集瓶颈；Brush 开发分支的新优化尚未接入。[详细记录](docs/PLY-VALIDATION-SCAN.md) · [逐次数据](docs/benchmarks/ply-validation-scan.json) · [实现提交](https://github.com/sakorman/web-scan/commit/c4ad755) · [NumPy 字段布局](https://numpy.org/doc/stable/user/basics.rec.html) · [Brush 开发记录](https://github.com/ArthurBrussee/brush/blob/1388f74c6fe0236f68ee4915564bf00e9d2e3747/CHANGELOG.md)

### 完整模型导出减少内存复制

- 改进：PLY / splat 从整数组 `tobytes()` 复制后写入改为直接写数组，保留完整 SH3、小端格式和归一化计算。两个历史实拍大模型各交错重复三次，转换进程峰值内存中位数由 214.89 / 172.05 MiB 降至 138.03 / 112.86 MiB，下降 35.77% / 34.40%；12 次输出逐字节一致。
- 验证：pipes / office 又分别完成 3,000 步真实 Metal 重建，14 / 14、26 / 26 定位，完整 SH3 和留出输出有效；旧代码重转这两份新模型仍得到完全相同的文件，下载及 Range 内容也一致。173 项后端、18 项前端、类型检查和构建通过；本地服务已恢复。
- 代价与限制：收益仅为主机端独立转换进程内存，不代表训练显存、模型压缩或端到端提速；仍需完整模型数组。下一步按实际大场景内存剖面决定是否分块，未移植新论文的增密算法。[完整记录](docs/EXPORT-MEMORY.md) · [逐次数据](docs/benchmarks/export-memory.json) · [实现提交](https://github.com/sakorman/web-scan/commit/a4d83ca) · [NumPy 直接写入](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tofile.html) · [近期置信度增密研究](https://arxiv.org/abs/2610.13541)

### 缓存任务恢复原始域评测

- 修复：真实 pipes 缓存任务训练成功后，原始域评测却因缺少原始相机失败。现将原始内参随 SfM 场景缓存保存，并为每次任务冻结照片摘要、尺寸和顺序；缓存评测直接校验并读取采集原图，无需额外复制照片或完整稀疏模型。
- 验证：pipes / office 各完成一组 500 步、512 像素的冷启动与缓存 Metal 重建，均为完整定位、SH3 和相机保真，6 张留出视角可在同一原始网格评分；历史两组原始域评分逐项不变。173 项后端、18 项前端、类型检查和构建通过。本轮只修复评测可用性，不把短训练波动写成画质或速度收益。
- 代价与限制：每任务多约 2–4 KB 清单及少量相机参数；旧缓存首次需重新求解，历史缺内参的缓存任务不能追溯补证，原图丢失或被修改时拒绝评分。下一步用缓存路径支持新的重复训练对照。[详细报告](docs/RAW-CACHE-EVALUATION.md) · [实测数据](docs/benchmarks/raw-cache-evaluation.json) · [实现提交](https://github.com/sakorman/web-scan/commit/b0a7ed1) · [COLMAP 格式](https://colmap.github.io/format.html) · [Brush 相机](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-render/src/camera.rs)

### 跨相机模型原始域评测

- 关键突破：新增 `compare_raw_quality.py`。它验证两次任务的原始照片摘要与留出视角，再用各自保存的 COLMAP 相机把渲染反投影到相同原始像素网格；PSNR / SSIM 只计双方有效区域交集，SSIM 进一步排除不完整的 11×11 窗口。不同去畸变参考图不再被错误地直接横比。
- 验证与取舍：对已完成的 ETH3D pipes / office SIMPLE_RADIAL 与 RADIAL 固定镜头任务复评；两组共同有效区域为 97.0812% / 96.5909%。RADIAL 的均值变化为 pipes +1.577282 dB / +0.05151203 SSIM，office +0.131782 dB / +0.01317179 SSIM；两份任务均保持完整 SH3 和相机工件，并导出同视角原始域图供人工复查。
- 代价与限制：原始域重投影需要逐像素逆畸变与双线性采样，只用于离线对照，不进入重建或网页预览。两场景各只跑一次，office 有两个视角小幅回落，且留出照片参与了上游 SfM；结果只佐证当前固定镜头选择，不能推广到自动、混合镜头、变焦或鱼眼，也不能声称训练加速。下一步在新的固定镜头采集重复配对并再评估外观差异。[完整记录](docs/SHARED-RADIAL.md) · [pipes 原始汇总](docs/benchmarks/shared-radial-raw-pipes.json) · [office 原始汇总](docs/benchmarks/shared-radial-raw-office.json) · [实现提交](https://github.com/sakorman/web-scan/commit/42c4b1f65a9c9a19e0d8de8aeb4f2bffb2da990c) · [COLMAP 投影模型](https://github.com/colmap/colmap/blob/main/doc/cameras.rst) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 同镜头 RADIAL 内参

- 关键突破：明确选择同镜头模式时，COLMAP 从 `SIMPLE_RADIAL` 改为 `RADIAL`，可估计固定镜头的第二个径向畸变系数；自动模式继续使用保守模型，任务报告记录实际 `camera_model`。不改匹配、训练、导出、照片或历史模型。
- 验证与取舍：固定 ETH3D pipes / office 原始照片，以 3,000 步、512 像素、30 万高斯上限、Brush 0.3.0、SH3、种子 42 和留出评估串行完成 SIMPLE_RADIAL 基线与 RADIAL 全流程。两场景均保持 14 / 14、26 / 26 定位，平均重投影误差由 0.9373 / 0.9691 降至 0.5676 / 0.7426 px；pipes 稀疏点 +36，office -28（1.1%）。两份 RADIAL PLY 均含 `f_rest_44`，相机和留出工件有效。
- 代价与限制：相机模型改变了去畸变画幅、相机和留出参考身份，不能横比 PSNR / SSIM；单次 SfM、训练和总耗时也不作提速结论。RADIAL 在少视角、重复纹理或非固定镜头上可能过拟合，故只保留给明确同镜头的照片，默认和混合设备路径保持不变。下一步如需跨内参比较，将渲染投回同一原始相机域，而不复用当前留出分数。[完整记录](docs/SHARED-RADIAL.md) · [公开汇总](docs/benchmarks/shared-radial.json) · [实现提交](https://github.com/sakorman/web-scan/commit/1049b5c90342305c0e8bfe7dc33b3e5fe5fd08e5) · [COLMAP 相机模型](https://github.com/colmap/colmap/blob/main/doc/cameras.rst) · [COLMAP FAQ](https://github.com/colmap/colmap/blob/main/doc/faq.rst) · [近期位姿研究](https://arxiv.org/abs/2508.17876) · [ETH3D](https://www.eth3d.net/datasets)

### 相对重投影残差复查

- 关键突破：质量报告新增“重投影一致性”。它用最终 COLMAP 稀疏点回投每张已定位照片，按照片统计有效观测的平均像素残差；只有高于本次中位数 1.3 倍、且至少有 12 个有效观测的照片才提示人工复查。它不删除照片、不修改位姿、不改 SfM 或训练。
- 验证与取舍：新增高残差识别与少于三张可测视角不输出的回归。固定共享内参、3,000 步、512 像素、30 万高斯上限、SH3、种子 42 和留出评估，对 ETH3D pipes / office 串行完成新 SfM 与 Metal 训练。pipes 14 / 14 定位，中位数 / 提示线 0.9488 / 1.2334 px，无提示；office 26 / 26，中位数 / 提示线 0.9725 / 1.2642 px，仅照片 6 为 1.3281 px（60 点）。两份最终 PLY 都含 `f_rest_44`；浏览器实际确认 office 的新分区、数值与“不自动删图或改变位姿”说明。
- 代价与限制：计算只遍历完成后的有效稀疏观测，未对关闭诊断进行配对测速，不把独立训练的耗时、点数或 PSNR / SSIM 写作优化收益。重复纹理、滚动快门、遮挡和相机模型近似都可能抬高残差；留出照片仍参与上游 SfM。下一步在含已知模糊、滚动快门和补拍前后的合法采集上量化命中率与误报率。[完整记录](docs/REPROJECTION-REVIEW.md) · [公开汇总](docs/benchmarks/reprojection-review.json) · [实现提交](https://github.com/sakorman/web-scan/commit/e457918d2dbf7b387a1d41846867847141321f6b) · [COLMAP 输出格式](https://colmap.github.io/format.html) · [近期位姿研究](https://arxiv.org/abs/2511.06765) · [ETH3D](https://www.eth3d.net/datasets)

## 2026-10-29

### 导出对照锁定留出照片身份

- 关键突破：重复导出基准在汇总前逐项锁定每张留出照片的文件名、参考图 SHA-256 和实际画幅；即使两个任务的训练 / 留出数量相同，只要参考照片不同也会拒绝生成比较结果。渲染图摘要不参与这项身份比对，因此不会把模型输出差异误判为输入不一致。
- 验证与取舍：新增缺失、重复、不完整和“同数量但参考摘要不同”的回归。用两份未改动的 Brush 适配器在冻结 ETH3D pipes / office 上串行完成四次 500 步 / 512 像素控制训练：分别为 12 / 2、22 / 4 训练 / 留出视角，两个变体在各场景的完整参考身份一致；4 个导出均含 SH3 的 `f_rest_44` 字段。短训练的 PSNR / SSIM 有自然波动，只验证评测链路，不作为画质或速度结论。
- 代价与限制：每次汇总多读取少量报告元数据，不改变 SfM、训练或导出；留出照片仍参与上游 SfM，匹配身份不使其成为独立端到端评测。后续新参数对照继续使用此检查，并至少重复两次后再讨论差异。[完整记录](docs/BENCHMARK-IDENTITY.md) · [公开汇总](docs/benchmarks/evaluation-identity.json) · [实现提交](https://github.com/sakorman/web-scan/commit/0344a5cd165d60887a43b66fa1ae2ddf233cdf40) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) · [ETH3D](https://www.eth3d.net/datasets)

### 尺度末段学习率筛查（未采用）

- 关键结论：将 Brush 尺度学习率日程的终点从 `0.006` 降至 `0.003` 后，pipes / office 留出 PSNR 分别下降 1.915650 / 0.074249 dB，SSIM 分别下降 0.01772300 / 0.00918543；默认日程保持不变。
- 验证与取舍：冻结 ETH3D pipes / office 的位姿、照片、留出集合和相机，固定 3,000步、512像素、15万高斯预算、SH3和种子42；两场景交换候选先后顺序，串行完成4次训练。pipes 为14 / 14定位、12 / 2训练/留出，office 为26 / 26、22 / 4；逐张参考摘要与渲染尺寸一致，4个输出均为完整 SH3 PLY。同视角查看显示 pipes 的管道控制器更软、橙墙渗色更重，office 的桌面和前景没有改善。
- 代价与限制：候选少372 / 185个高斯，PLY 少约86 / 43 KiB，但训练、评测和导出仅差 -0.0127 / +0.0303秒，低于一秒轮询精度，不能称为提速。每个设置只跑一次，不能估计方差；留出照片仍参与 SfM。后续只评估可验证的新稳定引擎或明确单变量假设。[完整记录](docs/SCALE-LR-END.md) · [公开汇总](docs/benchmarks/scale-lr-end.json) · [Brush 训练日程](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs#L70-L96) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 高阶 SH 学习率筛查（未采用）

- 关键结论：将 Brush 的高阶 SH 学习率尺度从默认 `20` 调到 `10` 后，两组室内留出图的 PSNR / SSIM 均回退：pipes 为 -0.513525 dB / -0.00691770，office 为 -0.140627 dB / -0.01360470；默认值保持不变。
- 验证与取舍：冻结 ETH3D pipes / office 的位姿、照片、留出集合和相机，固定 3,000 步、512 像素、15 万高斯预算、SH3与种子42；两场景交换候选先后顺序，串行完成 4 次训练。pipes 为14 / 14定位、12 / 2训练/留出，office 为26 / 26、22 / 4；逐张参考摘要与渲染尺寸一致，4 个输出均为完整 SH3 PLY。同视角查看没有改善管线控制器、桌面或前景黑区。
- 代价与限制：候选反而多132 / 246个高斯，最终 PLY 多约31 / 58 KiB；训练、评测和导出仅快 0.0166 / 0.0162 秒，低于一秒轮询精度，不能称为提速。每个设置只跑一次，不能估计方差；留出照片仍参与 SfM。后续只在可验证的新稳定引擎或明确的单变量假设下继续筛查。[完整记录](docs/SH-LEARNING-RATE.md) · [公开汇总](docs/benchmarks/sh-learning-rate.json) · [Brush 0.3.0 配置](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 优先复查视角

- 关键突破：质量报告把“稀疏轨迹支撑偏低”和“图像细节偏低”取严格交集，同一张已定位照片同时命中两项时才列为优先复查对象，并展示轨迹数和细节值。它只缩短人工回看路径：不删图、不改相机位姿、不调整训练或历史模型。
- 验证与取舍：重新导入 ETH3D pipes / office，固定共享内参、3,000 步、512 像素、30 万高斯预算、SH3、种子42和留出评测，串行完成新 SfM 与 Metal 训练。pipes 14 / 14 定位，1 张稀疏支撑偏低但没有低细节视角，交集为空；11,408 高斯、PSNR / SSIM 18.536480 / 0.75678825、29.51 秒。office 26 / 26 定位，6 张稀疏支撑偏低、3 张低细节，交集准确收敛为照片 4–6；14,514 高斯、22.490980 / 0.88416100、32.03 秒。两组完整 SH3、相机、留出图与 PLY / splat 导出均通过，浏览器实际核对 office 的新分区和下载面板。
- 代价与限制：交集仍可能是低纹理墙面而非失焦或坏图；空交集也不能证明采集完整。本轮提示不改 SfM 或训练，不能写作速度或画质提升；留出照片仍参与上游 SfM。后续用已知模糊、曝光变化和补拍后的同场景采集量化优先级的命中率。[完整记录](docs/CAPTURE-REVIEW.md) · [公开汇总](docs/benchmarks/capture-review.json) · [COLMAP 教程](https://colmap.github.io/tutorial.html) · [BAGS](https://arxiv.org/abs/2403.04926) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 相对图像细节诊断

- 关键突破：质量报告新增已定位照片的相对图像细节检查。它把灰度图缩到最长边 512 像素后比较边缘能量，低于本次中位数 25% 的照片才提示复查；不自动删除照片、不改相机、训练参数、模型或历史结果。提示明确保留大面积纯色、失焦、抖动、过曝和重压缩等多种可能，不能将单个分数当作失焦判定。
- 验证与取舍：对 ETH3D pipes / office 以共享内参、3,000 步、512 像素、30 万高斯预算、SH3、种子42和留出评测串行重建；缓存因位姿输出版本变化而重新求解。pipes 14 / 14 定位，细节中位数 / 提示线为 0.006142 / 0.001535、未提示任何照片，10,811 高斯、PSNR / SSIM 18.624418 / 0.75983120、29.31 秒。office 26 / 26，0.004133 / 0.001033，正确提示照片 4–6 的低细节墙面视角，14,611 高斯、21.261750 / 0.88082280、33.00 秒。两组完整 SH3、相机、留出图、PLY 和 splat 均有效；浏览器实际打开报告和下载面板，确认文字、模型文件及大小正确。
- 代价与限制：这不是清晰度绝对分数，也没有关闭诊断的配对测速，不能宣称画质或速度变化；留出照片仍参与 SfM。下一步用已知移动模糊与曝光变化的合法采集量化命中率和误报率。[完整记录](docs/IMAGE-DETAIL.md) · [公开汇总](docs/benchmarks/image-detail.json) · [Tenengrad 边缘能量说明](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=890060) · [BAGS](https://arxiv.org/abs/2403.04926) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 原地旋转提示

- 关键突破：把已有相机中心重合判定接入任务警告和质量报告。若至少 3 张已定位相机中心重合，会明确提示“仅转动镜头没有三维深度所需视差”，建议围绕目标小幅横移；不改变 COLMAP、训练、照片、模型或历史结果。
- 验证与取舍：矩阵回归保留少视角不判断、三张中心重合的退化路径。ETH3D pipes / office 均以 SfM 缓存复用、共享内参、3,000 步、512 像素、30 万高斯预算、SH3、种子42和留出评测串行完成：pipes 14 / 14 定位，10,840 高斯、PSNR / SSIM 18.994553 / 0.76057780、23.35 秒；office 26 / 26，14,617 高斯、22.210938 / 0.88326170、23.32 秒。两组相机中心均不重合，没有误报；完整 SH3、相机、留出图和 PLY 有效，浏览器实际复查质量报告。
- 代价与限制：这只显示已有判定，未和关闭提示做配对测速，不能宣称速度或画质变化。中心不重合也不能证明基线、重叠、遮挡、纹理和全表面覆盖；留出照片仍参与 SfM。下一步以含已知原地旋转段的合法采集量化命中率和误报率。[完整记录](docs/PARALLAX.md) · [公开汇总](docs/benchmarks/parallax.json) · [COLMAP 采集指导](https://colmap.github.io/tutorial.html) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

## 2026-10-28

### 拍摄朝向诊断

- 关键突破：质量报告新增相机光轴两两夹角分布。仅在至少 3 张已定位照片且夹角 p90 小于 20° 时提示“大多数相机朝向接近”；它与位置间隔、稀疏轨迹独立呈现，不动相机求解、训练参数、模型和历史任务。
- 验证与取舍：固定 ETH3D pipes / office 的公开照片、共享内参、3,000 步、512 像素、30 万高斯预算、SH3、种子42和留出评测，串行重建两次。pipes 14 / 14 定位，朝向中位 / p90 / 最大为 71.5° / 131.7° / 177.0°，11,104 高斯、PSNR / SSIM 18.612213 / 0.76559970、29.33 秒；office 26 / 26，68.1° / 120.2° / 168.2°，14,421 高斯、21.542286 / 0.87124693、32.69 秒。两组完整 SH3、相机、留出图和 PLY 有效；浏览器实际核对 office 质量报告正确显示新分区及范围说明。
- 代价与限制：本轮没有关闭诊断的配对测速，不能宣称性能或画质变化。朝向分散不等于位置、视差、遮挡和所有表面都已覆盖；留出照片仍参与 SfM，指标不是独立端到端评测。下一步在已知单朝向与环绕采集场景上量化命中率和误报率。[完整记录](docs/POSE-DIRECTION.md) · [公开汇总](docs/benchmarks/pose-direction.json) · [COLMAP 相机模型](https://colmap.github.io/cameras.html) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) · [SPFSplatV2](https://arxiv.org/abs/2509.17246)

### 辅助约束结束时刻筛查（未采用）

- 关键结论：将 Brush 透明度、尺度辅助约束的结束点从训练进度 `0.9` 对齐到增点停止的 `0.8`。pipes 的共同512网格均值 PSNR / SSIM 提高 0.676409 dB / 0.004467，但高斯数增加 5.08%；office 同时下降 0.373920 dB / 0.006722，且高斯数增加 1.31%。
- 验证与取舍：固定 ETH3D pipes / office 的相机、输入、留出照片、3,000步、512像素、15万高斯预算、SH3和种子42，以相反顺序各重复一次，完成8次串行训练。完整 SH3 PLY、相机、参考摘要和共同网格均通过校验；office 第二轮办公桌视角出现前景发黑与缺失，默认参数不改动。
- 代价与限制：训练、留出评测与导出均值差为 -0.03 s / +0.01 s，低于轮询精度，不能称为提速。两次重复只足以排除本候选；留出照片仍参与 SfM。[完整记录与截图](docs/AUX-LOSS-STOP.md) · [公开汇总](docs/benchmarks/aux-loss-stop.json) · [Brush 训练实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs#L143-L199) · [SteepGS](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Steepest_Descent_Density_Control_for_Compact_3D_Gaussian_Splatting_CVPR_2025_paper.html) · [AD-GS](https://doi.org/10.1145/3757377.3763993)

### 增点梯度阈值筛查（未采用）

- 关键结论：借鉴增密控制研究，将 Brush 的高梯度扩张阈值由 `4e-5` 提到 `8e-5`，两组模型约少 20% 高斯，但没有得到稳定的同画质提速。pipes 两次共同512网格均值 PSNR / SSIM 下降 0.291553 dB / 0.012075；office PSNR 增 0.312880 dB、SSIM 降 0.001683。
- 验证与取舍：冻结同一组 ETH3D 位姿、照片、留出视角和参考图摘要，以相反顺序各跑两次真实 GPU 训练。pipes / office 分别为 14 / 14、26 / 26 定位，完整 SH3、相机和评测图均通过；第二轮 pipes 候选在同视角出现明显管线变软与墙面渗色。默认参数和历史模型均不改动。
- 代价与限制：候选在 pipes 平均 23.6967 秒，和 23.6935 秒基线没有实际时延收益；office 约快 0.50 秒，但画质方向不一致。两次重复只足够排除该候选，不能概括其它阈值或场景；评估照片仍参与 SfM。[完整记录与截图](docs/GROWTH-THRESHOLD.md) · [公开汇总](docs/benchmarks/growth-threshold.json) · [Brush 配置](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs) · [原始3DGS增密参数](https://github.com/graphdeco-inria/gaussian-splatting#--densify_grad_threshold) · [Adaptive Density Control](https://arxiv.org/abs/2503.14274)

### 拍摄位置间隔诊断

- 关键突破：质量报告新增已定位相机的最近邻位置间隔提示。它在场景归一化尺度内计算中位数，并以 2.5 倍中位数标出相对孤立的位置；不依赖照片顺序、不改变相机、训练、模型或历史任务，与稀疏轨迹支撑分开呈现。
- 验证与取舍：新增矩阵、重合中心和少视角回归。固定共享内参、3,000 步、512 像素、15 万高斯预算、SH3、种子42和留出评测，串行重新完成 ETH3D pipes / office 两次真实任务：pipes 14 / 14 定位，`0007…` 间隔 0.255536（线 0.203706），11,180 高斯、PSNR / SSIM 18.814209 / 0.76881766、29.23 秒；office 26 / 26 定位，5 张相对孤立，14,605 高斯、22.289450 / 0.88654310、31.98 秒。两组完整 SH3、相机、留出图和 PLY 有效。
- 代价与限制：归一化距离不能跨项目比较，也不包含朝向、视场、遮挡、纹理或真实重叠；大间隔不必然是问题，小间隔也不能保证视差。独立 Brush 训练不可作为画质或速度提升结论，留出照片仍参与上游 SfM。下一步在连续手机采集和已知缺口场景核对提示的实际命中率。[完整记录与复现](docs/POSE-SPACING.md) · [公开汇总](docs/benchmarks/pose-spacing.json) · [基线](https://github.com/sakorman/web-scan/commit/5743261) · [COLMAP 拍摄指导](https://colmap.github.io/tutorial.html) · [COLMAP 相机模型](https://colmap.github.io/cameras.html) · [SPFSplatV2](https://arxiv.org/abs/2509.17246)

## 2026-10-27

### 高像素照片安全归一化

- 关键突破：移动端原图不再在 2400 万像素处提前拒绝；服务端现接受不超过 4800 万像素的图片，在完整解码前检查尺寸，再按原有 2400 像素长边规范化。有效 35mm 等效焦距继续保留，项目中会记录源图与最终尺寸；16 MiB 单文件、200 张 / 512 MiB 项目容量没有放宽。
- 验证与取舍：6000×5000（3000 万像素）边界图完成完整上传，得到 2400×2000 输出、焦距 28 和可追溯元数据；另有缩小阈值的缩放、元数据和超限拒绝回归。重新导入 ETH3D 实拍并串行跑完 3,000 步 / 512 像素 / 15 万高斯共享内参任务：pipes 14 / 14 定位，10,903 高斯、PSNR / SSIM 18.793522 / 0.760213、29.13 秒；office 26 / 26 定位，14,323 高斯、21.803417 / 0.87744385、31.84 秒。两组完整 SH3、相机、留出图与 PLY 均有效。
- 代价与限制：48MP 是解码安全边界，不代表更高像素一定改善位姿或画质；本轮 ETH3D 输入已是 1600×1067，只能确认普通导入与重建未回退，不能把独立 Brush 运行当作画质或速度提升。留出照片参与过上游 SfM，下一步补充真实手机高像素、不同方向和编码的内存测试。[完整记录与复现](docs/HIGHRES-INGEST.md) · [公开汇总](docs/benchmarks/highres-ingest.json) · [基线](https://github.com/sakorman/web-scan/commit/e64fb47) · [Pillow 像素安全限制](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.MAX_IMAGE_PIXELS) · [COLMAP 相机模型](https://colmap.github.io/cameras.html) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 稀疏视角支撑诊断

- 关键突破：质量报告新增已定位照片的稀疏轨迹支撑提示。它只统计轨迹长度不少于 2、重投影误差低于 4 px 的点，并按当前任务中位数设置 64～300 的相对提示线；不是模型质量分数，也不改动相机、训练参数或历史模型。
- 实测与取舍：固定共享内参、3,000 步、512 像素、15 万高斯预算、SH3、种子42和留出评测，串行完成 ETH3D pipes / office 两次真实 Metal 任务。pipes 全部定位 14 / 14，其中 1 张照片为 111 / 113；office 全部定位 26 / 26，其中 5 张为 63～112 / 122。两次完整 SH3、相机和留出输出均有效；任务分别为 29.07、32.90 秒。诊断不声称画质或提速，留出照片仍参与上游 SfM。
- 代价与限制：低支撑可能是小范围或无纹理区域，高支撑也不能证明表面覆盖完整；它只提供补拍/复查线索。7 项聚焦回归、147 项后端、18 项前端、类型和生产构建通过；浏览器实际验证报告、关闭、拖动和桌面/手机布局，未恢复方向按钮或悬浮提示。后续在连续手机采集、反光材质和混合镜头照片上验证提示的有效性。[完整数据与复现](docs/SPARSE-COVERAGE.md) · [公开汇总](docs/benchmarks/sparse-coverage.json) · [基线](https://github.com/sakorman/web-scan/commit/dca4c3f) · [COLMAP 教程](https://colmap.github.io/tutorial.html) · [SparseSurf](https://ojs.aaai.org/index.php/AAAI/article/view/36531)

### 低透明度均值噪声筛查（未采用）

- 关键结果：仅将 Brush 对低透明度高斯的均值噪声从 `40` 降到 `20` 后，pipes 的共同512网格 PSNR / SSIM 增加 1.03641 dB / 0.018275，但 office 下降 0.56947 dB / 0.007398；不以单场景收益替换默认参数。
- 实测与取舍：固定 ETH3D 位姿、输入摘要、留出照片、3,000步、512像素、15万高斯预算、SH3 和种子42，串行完成两场景各一组真实 Metal 训练，只切换均值噪声。四个输出通过完整SH3、相机、留出照片和共同网格复评；候选仅少 0.4% / 1.9% 高斯，耗时无显著差异，既不是稳定压缩也不是提速。上游将这类噪声保持到训练末尾，当前证据不足以削弱默认值。后续优先评估采集覆盖或可验证的几何约束。[完整记录、截图与复现](docs/MEAN-NOISE.md) · [公开汇总](docs/benchmarks/mean-noise.json) · [基线](https://github.com/sakorman/web-scan/commit/0efaaef) · [Brush 0.3.0 配置](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs) · [上游改动](https://github.com/ArthurBrussee/brush/commit/9fc23abdbdc99cfee1bebb31197d6927a0c89c7c) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 高梯度扩张比例筛查（未采用）

- 关键结果：将 Brush 每轮细化的高梯度扩张比例从 `0.1` 提到 `0.2`，pipes / office 的共同512网格 SSIM 增加 0.00860 / 0.01325，但 PSNR 分别下降 0.25367 / 0.76810 dB。候选分别多出 365.32% / 278.26% 的高斯，训练、评测和导出慢约 21.7%，不作为默认质量档。
- 实测与取舍：固定 ETH3D 相机、输入摘要、留出照片、3,000步、512像素、15万高斯预算、SH3 和种子42，只切换扩张比例；两场景各完成一组串行训练、完整SH3检查与共同网格复评。pipes 的单张留出图里斜向漂浮线条较少，但全视角 PSNR 与模型代价均不支持接入。后续应优先改善拍摄覆盖或引入有验证的几何监督，而不是单纯扩张更多高斯。[完整记录、截图与复现](docs/GROWTH-SELECT.md) · [公开汇总](docs/benchmarks/growth-select.json) · [基线](https://github.com/sakorman/web-scan/commit/b16428b) · [Brush 0.3.0 细化实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs#L398-L432) · [AD-GS](https://doi.org/10.1145/3757377.3763993)

### 透明度正则筛查（未采用）

- 关键结果：将 Brush 原始 opacity 正则从 `1e-9` 提到 `1e-7` 后，pipes / office 的共同512网格 SSIM 分别增加 0.00289 / 0.00421，但 PSNR 分别下降 0.63059 / 0.02513 dB；pipes 的管道接头与门板边界更软。默认权重不变，不把更小 PLY 或近似相同用时写成优化。
- 实测与取舍：固定 ETH3D 已定位相机、输入摘要、留出照片、3,000步、512像素、15万高斯预算、SH3 和种子42，只切换透明度权重；两场景各完成一组串行训练、原生留出评测、完整SH3检查和共同网格复评。候选高斯数少 10.06% / 6.72%，时间差不足 0.01 秒，无法抵消画质退化。后续优先从采集覆盖和位姿约束排查漂浮物，而不是继续提高这一单项权重。[完整记录、截图与复现](docs/OPACITY-LOSS.md) · [公开汇总](docs/benchmarks/opacity-loss.json) · [基线](https://github.com/sakorman/web-scan/commit/fd092ee) · [Brush 0.3.0 训练实现](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/train.rs#L187-L205) · [EFA-GS](https://arxiv.org/abs/2508.02493)

### 200 步增点间隔筛查（未采用）

- 关键结果：应用原有的 100 步细化改为 Brush 默认的 200 步后，pipes / office 的训练、留出评测和导出各少约 1 秒，但高斯数减少 65.47% / 64.09%。统一512评分的 PSNR 分别下降 0.41125 / 0.30482 dB，SSIM 下降 0.02123 / 0.01876；细管、接头和门板线条也更软。默认仍为 100 步，不把更小模型或单次用时当作同画质提速。
- 实测与改动：固定已定位的 ETH3D 位姿、输入摘要和留出图，3,000 步、512 像素、15万高斯预算、SH3、种子42，只切换细化间隔；pipes按100→200、office按200→100串行运行。导出基准补齐普通任务的场景、相机和报告工件，评分脚本会先校验相机、留出照片和参考摘要，再以双方原生512网格复评。32项导出 / 评测相关测试通过；4个模型均通过完整SH3校验。
- 代价与限制：每个场景只有一组配对筛查，不能估计一般性能；留出照片参与过上游SfM，也不是独立端到端评测。第一轮候选包装器误拦截了版本读取，没有产出候选模型；修正后以新目录完成四次训练，未把不完整首轮混入结果。后续优先从采集覆盖和位姿质量入手，而不是继续扩大细化间隔。[完整记录、截图与复现](docs/REFINEMENT-200.md) · [公开汇总](docs/benchmarks/refine-every-200.json) · [基线](https://github.com/sakorman/web-scan/commit/1564b8c) · [Brush 0.3.0 配置](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs) · [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

### 已知焦段冲突不再自动共享内参

- 关键突破：上传和样本准备会保留可用的 35mm 等效焦距。自动模式定位不足时，只有照片尺寸一致且所有已知焦距一致才尝试同镜头内参；缺失焦距不改变既有流程。报告同步记录已知焦距集合与未重试原因，避免同尺寸变焦照片被自动合并。
- 验证：office 无焦距提示的 26 张实拍复跑仍为 20 / 26 自动定位，随后以同镜头候选恢复至 26 / 26、2,497 稀疏点，完整 SfM 为 19.3354 秒。另做压缩像素不变、仅写入 24 mm / 48 mm 提示的副本，自动模式已直接定位 26 / 26，因定位率充足未进入共享分支；低定位率冲突分支由回归测试覆盖。144 项后端、18 项前端、类型检查和构建通过，本地服务已重启。未重跑 GPU 训练，不把该位姿保护写成画质或速度收益。[完整记录与复现](docs/CAMERA-FALLBACK.md) · [公开汇总](docs/benchmarks/camera-fallback.json) · [前序回退实现](https://github.com/sakorman/web-scan/commit/a3fec38)
- 代价与限制：检查只读取已保存的最小 EXIF 焦距字段，不能识别缺失或错误元数据；变焦、双摄或混合设备仍应保持自动模式或手动选择。依据 [COLMAP 相机模型](https://github.com/colmap/colmap/blob/main/doc/cameras.rst) 对共享内参的适用边界，后续需要用真实混合镜头采集补充覆盖。

## 2026-10-26

### 自动内参的保守回退

- 关键突破：同尺寸的 ETH3D office 照片在自动内参下只定位 20 / 26 张；同镜头重试定位 26 / 26 张，稀疏点 1,806 → 2,501，平均重投影误差仅 0.95299 → 0.97011 px。自动模式现在只在同尺寸且定位率低于 90% 时重试；重试还必须同时增加定位数、稀疏点，并把误差控制在首轮的 110% 内，才会采用。
- 实测：office 完整位姿阶段为 19.2353 秒（首轮 11.0070 秒加重试 7.9977 秒），随后 3000 步 / 512 像素留出训练完成，生成 14,560 个高斯和 3.28 MiB 完整 SH3 PLY。评分为 PSNR 21.30112、SSIM 0.87967，但留出视图由 3 张变为 4 张，不能与旧自动结果直接比较。pipes 已定位 14 / 14，没有触发重试。质量报告会显示实际采用的相机模式与两轮定位数。[完整记录、数据和复现](docs/CAMERA-FALLBACK.md) · [公开汇总](docs/benchmarks/camera-fallback.json) · [实现](https://github.com/sakorman/web-scan/commit/a3fec38) · [前序基线](https://github.com/sakorman/web-scan/commit/a3874cc)
- 代价与限制：这用额外的 SfM 时间换取覆盖，不是提速；同尺寸也不能证明未变焦。共同拍摄视角仍有墙面、显示器边缘发软和轻微漂浮亮斑，下一步用精细档和更多不同镜头的实拍复核。参考 [COLMAP 相机模型](https://github.com/colmap/colmap/blob/main/doc/cameras.rst)、[COLMAP 教程](https://github.com/colmap/colmap/blob/main/doc/tutorial.rst) 与 [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)。

### 顺序匹配筛查（未采用）

- 关键结果：连续 TUM desk 的 SfM 从 34.1641 秒降到 21.3348 秒，96 张照片仍全部定位；但 3000 步留出 PSNR / SSIM 从 23.11717 / 0.84490 降到 22.85436 / 0.84011，且高斯数减少 13.94%。
- ETH3D pipes / office 的匹配时间也变短，却分别少定位 3 / 2 张照片，稀疏点减少 49.54% / 52.88%。默认仍用穷举匹配；顺序方式只保留为有序连续照片的显式筛查工具，不影响既有任务或模型。[基线](https://github.com/sakorman/web-scan/commit/b82376d) · [完整记录与复现](docs/SFM-SEQUENTIAL.md) · [公开汇总](docs/benchmarks/sfm-sequential.json)
- 全量回归先发现无效参数会在校验前加载原生 PyCOLMAP；已改为先拒绝无效方式或重叠范围。顺序匹配、图像顺序和缓存 11 项聚焦回归，以及 141 项后端、18 项前端、类型检查和构建均通过。
- 参考 [COLMAP 配对说明](https://github.com/colmap/colmap/blob/main/doc/tutorial.rst) 与 [PyCOLMAP 顺序配对 API](https://colmap.github.io/legacy/3.13/pycolmap/pycolmap.html)。一次运行不足以下结论；后续需在更多连续采集和重复中验证定位完整性。

### 限制评分到共同原生尺寸

- 关键修复：128像素渲染不再因请求512而被隐式放大。报告同时记录请求上限、共同原生上限和逐视角尺寸，处理短边舍入及首张照片较小的旧报告；尺寸不足时明确报错。
- 真实128像素对照已复现旧行为，修复后回到原生尺寸；已有512像素pipes / office的像素摘要与三项指标保持一致，142个原文件不变。136项后端、18项前端、类型与构建通过。本地服务已恢复，历史模型与下载入口正常。[基线](https://github.com/sakorman/web-scan/commit/9a20934) · [数据、图示与限制](docs/SCORING-SIZE.md)
- 参考[3DGS评测实现](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/metrics.py)和[LPIPS](https://github.com/richzhang/PerceptualSimilarity)。这是评分尺度修正，不是模型画质或训练提速；旧成绩保留，后续基线不混用两种尺度。

### 长训练模型的感知复查 · [9a20934](https://github.com/sakorman/web-scan/commit/9a20934)

- 关键结果：给已有12个6000步模型补齐72对LPIPS评分。office平均0.28580 → 0.29160（低为好），8组视角与重复对照中7组变差，与PSNR / SSIM下降一致；pipes均值改善，TUM变化小，默认接入结论保持。
- 约53秒完成补评分，760个原始文件摘要前后一致，原PSNR / SSIM完整复现。复查office四个模型及两个候选漫游，正常加载；直接复用已有截图，没有重新训练。同步更正旧文档的pipes评分口径、模型总数和论文链接。[基线](https://github.com/sakorman/web-scan/commit/9083b95) · [数据、截图与局限](docs/PERCEPTUAL-LONG.md)
- 参考[LPIPS](https://arxiv.org/abs/1801.03924)与[2026年感知优化论文](https://arxiv.org/abs/2603.23297)。两次重复不作显著性结论；保留联合指标基线，不为追求通过而重复同一实验。

### 增加留出图感知评分 · [9083b95](https://github.com/sakorman/web-scan/commit/9083b95)

- 关键进展：对照脚本可选离线LPIPS-VGG，和PSNR / SSIM使用相同RGB像素；记录评分器、权重及处理后图片摘要，拒绝缺失 / 重复 / 无效分数，相机或留出参考不一致时先报错。
- 新跑两组500步默认损失，复用此前感知损失模型。pipes / office的LPIPS为0.65909 → 0.59806、0.49388 → 0.48158（低为好），但只有单次短训练，且训练与评分共用VGG，默认LPIPS仍关闭。127项后端、18项前端、类型和构建通过；四个模型加载、两个新模型漫游正常。[基线](https://github.com/sakorman/web-scan/commit/594134f) · [成绩、成本与截图](docs/PERCEPTUAL-EVAL.md)
- 参考[LPIPS论文](https://arxiv.org/abs/1801.03924)、[官方实现](https://github.com/richzhang/PerceptualSimilarity)及[近期感知优化研究](https://machinelearning.apple.com/research/drop-in)。保留评测工具，下一步先给已有长训练结果补分，避免重复重建。

### 冻结 LPIPS 预训练参数（实验修复） · [594134f](https://github.com/sakorman/web-scan/commit/594134f)

- 关键进展：查出感知网络权重被无用求导，加载后冻结18组权重和13组偏置，保留预测图梯度。512像素的pipes / office均完成500步重建，此前pipes会申请约7.80GB缓冲并失败，不需要降低输入分辨率。
- 参数回归先失败后通过，3项GPU测试通过，所测LPIPS分数相同、预测梯度最大差1.75e-10。六次重建、完整SH3、14张留出图、四个模型加载及三个候选漫游通过；补丁在干净源码副本中复现一致。[基线](https://github.com/sakorman/web-scan/commit/c7d2a2b) · [实测、补丁与截图](docs/LPIPS-FROZEN.md)
- 同样启用LPIPS的128像素对照平均56.43 → 37.33秒，减少约34%，但平均PSNR / SSIM下降；512像素仍需333～358秒，默认LPIPS保持关闭。保留计算修复，下一步验证感知质量与成本。[LPIPS论文](https://arxiv.org/abs/1801.03924) · [官方冻结特征网络实现](https://github.com/richzhang/PerceptualSimilarity/blob/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/pretrained_networks.py)

## 2026-10-25

### LPIPS 低分辨率资源边界（未采用） · [c7d2a2b](https://github.com/sakorman/web-scan/commit/c7d2a2b)

- 关键结果：将LPIPS目标长边从512降到128后可以完成训练，但pipes 500步平均耗时从2.11秒增至71.99秒，PSNR下降0.450 dB、SSIM下降0.00366；低分辨率结果不用于质量结论，也不启用默认LPIPS。
- 四次真实照片重建、完整SH3、两个模型浏览器加载和拖动漫游通过；确认512失败是资源峰值问题，下一步应做特征分块或Metal内存控制，而不是降低产品分辨率。[完整记录、论文和截图](docs/LPIPS-LOWRES.md)

### LPIPS 感知损失试验（未采用）

- 关键结果：项目内置LPIPS在Apple Metal第一组候选反向阶段申请约7.80 GB缓冲，触发 `BufferTooBig`，没有生成候选模型；基线500步正常完成约4.15秒。停止扩大试验，不把它写成画质结论。
- 记录了失败边界、内置权重和资源代价，默认仍使用SSIM / L1，原照片和历史模型不变。下一步若继续研究需先做VGG特征分块或降低峰值显存。[完整记录](docs/LPIPS-PILOT.md)
- 参考[Apple感知优化研究](https://machinelearning.apple.com/research/drop-in)和[TurboGS](https://proceedings.mlr.press/v306/dong26k.html)。论文中的WD-R、稀疏采样和结构感知损失没有直接移植到本地Metal训练器。

### SSIM 权重短对照（未采用）

- 关键结论：将现有 `ssim_weight` 从0.2提高到0.3，pipes平均SSIM提高0.00862但PSNR下降0.2823 dB，超过筛查门槛；office两项指标通过。默认仍保持0.2，不把单一SSIM提升当作整体画质收益。
- 同一尾部修复二进制完成pipes / office八次1000步对照，完整SH3、四个模型加载和拖动漫游通过；没有新增源码或默认参数改动。[基线](https://github.com/sakorman/web-scan/commit/13a1a2a) · [结果、论文和截图](docs/SSIM-WEIGHT.md)
- 参考[Apple感知优化研究](https://machinelearning.apple.com/research/drop-in)和[TurboGS](https://proceedings.mlr.press/v306/dong26k.html)。它们使用更完整的感知损失或稀疏采样方案，本轮没有移植；下一步若继续研究需加入LPIPS / DISTS和人眼对照。

### 张量尾部修复的默认质量档复核（未采用）

- 关键结论：修复后6000步 / 1024目标长边三场景12次对照中，pipes和TUM通过筛查，office平均PSNR下降0.264 dB、SSIM下降0.00760，超过预设门槛；三场景耗时均略慢，不接入默认引擎。
- 补齐Brush与CubeCL依赖覆盖、Cargo锁文件摘要、完整SH3、72,000条消费记录和六张同视角原生图片。浏览器加载及拖动漫游正常；保持官方Brush、原照片和历史模型不变。[基线](https://github.com/sakorman/web-scan/commit/442b49a) · [完整默认档报告](docs/SSIM-TAIL-DEFAULT.md)
- 继续参考[SSIM论文](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)、[CubeCL实现](https://github.com/ArthurBrussee/cubecl/blob/43580a8c294f3a8140921c26f6378a12aef82881/crates/cubecl-std/src/tensor/contiguous.rs)和[Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting/)。该修复解决已复现的输入漏写，但没有被证据支持为整体质量或速度提升。

### SSIM输入尾部复制修复（实验）

- 关键突破：把626×469异常缩小到锁定CubeCL连续复制的向量尾部；修复打包向量宽度必须整除总元素数后，624～628宽度全部无漏写，未填充的TUM组件探查恢复一致。
- 组件回归、6项SSIM / 梯度测试、三场景12次短重建、完整SH3和浏览器拖动漫游通过；短训练没有一致画质或速度收益，正式Brush不替换，也没有修改照片或相机。保留修复前后证据与下一步长档复核。[基线](https://github.com/sakorman/web-scan/commit/7abc8f2) · [完整记录、补丁与截图](docs/SSIM-TAIL.md)
- 参考[SSIM论文](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)、[CubeCL连续复制实现](https://github.com/ArthurBrussee/cubecl/blob/43580a8c294f3a8140921c26f6378a12aef82881/crates/cubecl-std/src/tensor/contiguous.rs)和[Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting/)。只采用输入写入修复，不把短训练分数写成整体质量提升。

### 参考二阶矩与尺寸边界（实验）

- 关键进展：改存参考二阶矩后，五组实拍 / 尺寸组合的SSIM图及预测梯度与原公式一致；同时查出626×469输入的局部重复性异常，原路径也会出现，补两列的组件对照恢复一致，根因尚待定位。
- 两项缓存回归、release构建、八次1000步重建与浏览器拖动漫游通过。第一次参数更新后仍有运行差异，画质没有一致提升；保留实验开关，暂缓长训练和默认接入。补列没有用于训练照片或相机。[基线](https://github.com/sakorman/web-scan/commit/63a4fdd) · [数据、截图与下一步](docs/SSIM-MOMENTS.md)
- 参考[SSIM论文](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)、[fused-ssim Metal实现](https://github.com/rahul-goel/fused-ssim/blob/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38/ssim.mm)及[Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting/)。未移植CUDA增点策略，未把局部数值改善写成整体画质或速度提升。

### 参考统计缓存的默认档复核（未采用） · [63a4fdd](https://github.com/sakorman/web-scan/commit/63a4fdd)

- 关键结论：6000步、1024目标分辨率的三场景12次对照仍较快，但pipes平均PSNR下降0.480 dB、SSIM下降0.01120，超过事先设定的门槛，不启用默认缓存。office与TUM通过本轮筛查，不能据此保证其他场景不退化。
- 沿用同一实验引擎，只切换缓存；保留72,000条追踪、完整SH3、同视角成绩和8张原生渲染图。浏览器加载及拖动漫游正常，缓存数据为189～255 MiB；未重测SfM和端到端耗时。下一步单独检验参考方差的运算分组，尚无已验证修复。[基线](https://github.com/sakorman/web-scan/commit/305e826) · [完整记录与截图](docs/SSIM-REFERENCE-DEFAULT.md)
- 参考[SSIM论文](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)、[fused-ssim](https://github.com/rahul-goel/fused-ssim)和[Faster-GS论文](https://fhahlbohm.github.io/faster-gaussian-splatting/assets/hahlbohm2026fastergs.pdf)。耗时下降没有通过全部画质检查，未作为同画质提速发布。

## 2026-10-24

### 复用SSIM参考统计量（实验） · [305e826](https://github.com/sakorman/web-scan/commit/305e826)

- 关键进展：固定3000步、512像素，三场景12次对照的训练、评估与导出平均少约2秒，降幅约5%～9%。参考照片的均值和方差按图像路径及尺寸缓存，256 MiB上限外回到原计算；本轮缓存数据为47～252 MiB。
- 数值 / 梯度、容量和需梯度参考图回退检查通过，完整SH3及浏览器漫游正常。pipes平均SSIM略降，尚未确认质量不退化；保留实验开关，先验证默认质量档，再决定替换正式引擎。[基线](https://github.com/sakorman/web-scan/commit/088494e) · [数据、截图与代价](docs/SSIM-REFERENCE.md)
- 参考[SSIM原论文](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)、[fused-ssim](https://github.com/rahul-goel/fused-ssim)和[Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting)。本轮复用固定参考项，未移植CUDA或MPS融合内核。

### SSIM统计合批（未采用） · [088494e](https://github.com/sakorman/web-scan/commit/088494e)

- 关键结论：五组统计量合成两批后，数值和梯度检查通过，但Metal组件计时中位数慢了13.1%～15.4%，不启用默认。前向高层卷积调用减少，不等于底层执行更快。
- 保留原始基线运算顺序，排除早期重排基线的探查。3项测试、release构建、四次真实照片短重建与浏览器漫游检查通过；取消无收益的长训练对照，正式引擎和历史模型保留。[基线](https://github.com/sakorman/web-scan/commit/46703c9) · [数据、截图与局限](docs/SSIM-BATCH.md)
- 参考[fused-ssim](https://github.com/rahul-goel/fused-ssim)和[Faster-GS论文](https://fhahlbohm.github.io/faster-gaussian-splatting/assets/hahlbohm2026fastergs.pdf)。本轮只做Burn张量合批，没有移植融合内核；下一步验证Wgpu融合的可行性。

### 训练阶段耗时剖面与近期研究（实验） · [46703c9](https://github.com/sakorman/web-scan/commit/46703c9)

- 研究[Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting/assets/hahlbohm2026fastergs.pdf)、[官方代码](https://github.com/nerficg-project/faster-gaussian-splatting)和[fused-ssim](https://github.com/rahul-goel/fused-ssim)，把CUDA / MPS实现与本机Burn/Wgpu/Metal边界分开记录。
- 三场景12次训练中同步采样forward、loss、backward、update。backward随高斯数量增长最明显，TUM desk从6.541 ms增至9.656 ms；profile会改变调度，不作为速度结论，不替换正式训练器。
- 完整SH3、同相机评分、浏览器加载与拖动漫游通过；保留原始阶段记录，下一步做不改变数学结果的SSIM统计批处理微基准。[实测、截图和研究链接](docs/STAGE-PROFILE.md)

## 2026-10-23

### 三场景图像缓存与近期研究（未采用） · [7807baa](https://github.com/sakorman/web-scan/commit/7807baa)

- 关键结论：复用GPU图像张量可省掉97.2%～99.6%的重复转换，但三场景训练耗时基本不变，缓存保留23.6～189 MiB图像数据，因此不默认启用。
- ETH3D两组和TUM 96帧共完成12次同相机重建；GPU缓存正确性、完整SH3、留出评分和浏览器漫游检查通过。保留原照片和历史模型，下一步先测GPU光栅化、损失及优化器开销。[基线](https://github.com/sakorman/web-scan/commit/4670af9) · [完整实测与截图](docs/TENSOR-CACHE.md)
- 本轮参考：[Faster-GS论文](https://fhahlbohm.github.io/faster-gaussian-splatting/assets/hahlbohm2026fastergs.pdf)与[官方代码](https://github.com/nerficg-project/faster-gaussian-splatting)、[FastGS](https://github.com/fastgs/FastGS)、[EffGS预印本](https://arxiv.org/abs/2609.39553)。区分CUDA与本机Metal，未把论文倍速当作本地结果。

### 固定增点索引顺序（实验） · [4670af9](https://github.com/sakorman/web-scan/commit/4670af9)

- 在实验训练器中先排序当前高斯索引，再读取父高斯属性和分配随机偏移；回归验证不同遍历顺序下的对应关系、成员和关闭开关时的行为。候选116次增点 / 裁剪调用全部升序。
- 八次3000步同相机训练中，pipes平均PSNR / SSIM提高，office均值略降，实际选中集合和最终模型仍变化；保留实验开关，不替换正式引擎，也不宣称完整确定性。
- 完整SH3、输入与评估摘要、浏览器加载和拖动漫游检查通过。排序增加CPU工作，快照与轮询影响耗时，未建立提速结论；未重测SfM和端到端时间。下一步用已有TUM密集照片补充同相机质量对照。[基线](https://github.com/sakorman/web-scan/commit/fd349f0) · [完整记录、截图与限制](docs/REFINE-ORDER.md)

### 单独调整旋转稳定项（未采用） · [fd349f0](https://github.com/sakorman/web-scan/commit/fd349f0)

- 在实验训练器中只为旋转参数设置 `epsilon=1e-8`，其余参数保留 `1e-15`；覆盖值随优化器状态保存。实际GPU状态测试通过，四次候选的120条初始化和增点 / 裁剪记录均保留覆盖值。
- 八次同相机3000步训练中，早期旋转差异缩小，但 pipes / office 平均 PSNR 分别由19.0128 / 21.5642降至18.1541 / 20.8113，平均SSIM也下降，未采用。最终模型仍有波动，不能用参数差异缩小代替画质收益。
- 完整SH3、评估输出、浏览器加载与拖动漫游检查通过；计时包含观测开销，未声称提速，未重测SfM与端到端时间。暂停提高稳定项的尝试，下一步单独检查增点索引顺序。[基线](https://github.com/sakorman/web-scan/commit/ed2cf5c) · [数据、截图与限制](docs/ROTATION-ADAM.md)

## 2026-10-22

### Adam 稳定项与首轮梯度（未采用） · [ed2cf5c](https://github.com/sakorman/web-scan/commit/ed2cf5c)

- 记录首轮实际梯度和原始四元数，确认近零旋转梯度在 `epsilon=1e-15` 时仍产生接近 `0.001` 的更新；八次实际更新与独立公式核对的最大误差小于 `3.24e-8`。
- 将所有参数组的 epsilon 改为 `1e-8`，两场景各两次同相机对照中，早期旋转差异缩小，但最终模型仍不确定，pipes 平均 PSNR 17.5624 → 17.1881。未改默认参数，保留实验追踪与结果。
- 八次3000步训练、完整SH3、评估输出和浏览器拖动漫游检查通过。梯度读回与状态快照有同步开销，未把耗时差当作提速，未重测 SfM 与端到端时间。下一步单独验证旋转组，避免影响其它参数的收敛。[基线](https://github.com/sakorman/web-scan/commit/7004e98) · [数据、同视角图片与限制](docs/ADAM-EPSILON.md)

### 补传 GPU 随机种子（实验） · [7004e98](https://github.com/sakorman/web-scan/commit/7004e98)

- 定位到当前依赖组合中 Burn 与 CubeCL 使用不同随机状态；只设置 CLI 种子时，训练前的旋转和透明度就已不同。补传 GPU 种子，实际 Normal / Uniform 张量回归测试先复现失败，再通过。
- 四次定位实验、八次固定条件对照完成。候选两场景的初始完整 PLY 各自逐字节一致，但第一次参数更新后仍分叉，最终模型仍有变化；保留实验修正，未替换正式引擎。
- 完整 SH3、同相机评分与浏览器加载、拖动漫游检查通过。快照带来 GPU 同步和读回开销，两次短训练不足以确认画质或速度收益；未重测 SfM 与端到端时间。下一步检查首轮梯度与优化器更新。[基线](https://github.com/sakorman/web-scan/commit/83afb9f) · [实测、截图与限制](docs/GPU-SEED.md)

### 点编号读取与初始化排序（实验） · [83afb9f](https://github.com/sakorman/web-scan/commit/83afb9f)

- 发现 Brush 二进制点编号按错误字节序读取，ID `1` 会变成 `72057594037927936`。新增二进制 / 文本一致性测试先复现失败，再改为小端读取；8 项读取测试和2项初始化测试通过，坐标、颜色与轨迹载荷一致。
- 修正后按真实编号排序，两场景的点序列各自重复一致，但首次采样权重与模型仍变化。八次正式训练的画质有升有降，未替换官方引擎；修正前的八次探查另存，不混入最终统计。
- 完整 SH3、参考图与真实点编号核对通过，浏览器加载和拖动漫游正常。保留修正及实验开关，下一步区分随机初始化与首轮计算的差异；本轮未重测 SfM 或端到端速度。[基线](https://github.com/sakorman/web-scan/commit/8fca097) · [实测、截图与限制](docs/INIT-ORDER.md)

## 2026-10-21

### 固定加权采样与初始化追踪（实验） · [8fca097](https://github.com/sakorman/web-scan/commit/8fca097)

- 在独立 Brush 构建中，给高斯加权采样增加由 CLI 种子初始化、跨调用保留的 RNG；相同权重流的重复测试通过，5 项采样测试全部通过。
- 两场景各四次正式训练的照片消费序列一致，但同一初始点集合出现四种编号遍历顺序，第一次采样的权重也已不同。模型仍不确定，不能把画质波动全部归因于采样种子；下一步先固定初始化点顺序。
- 八次 3000 步训练、两次验收和浏览器漫游检查通过。平均 PSNR 未改善，保留实验补丁，不替换正式引擎；计时只覆盖训练、评估和导出，未声称提速或确定性收益。[基线](https://github.com/sakorman/web-scan/commit/1676da3) · [完整追踪、同视角图片与局限](docs/SAMPLING-SEED.md)

### 单生产任务读图实验（未采用） · [1676da3](https://github.com/sakorman/web-scan/commit/1676da3)

- 在独立 Brush 源码构建中增加实际消费照片的顺序追踪，对 10 / 1 个图像生产任务做两场景各两次对照；八次正式训练的 24,000 条记录完整。单生产任务的照片序列各场景两次一致，但模型仍不同。
- 同相机评分中，pipes / office 平均 PSNR 分别由 18.024 / 20.472 降至 17.186 / 19.747，未通过画质要求；不替换正式引擎。所有模型保留完整 SH3，浏览器加载与拖动漫游正常，仍有拉丝和细节缺失。
- 保留 Apache-2.0 实验补丁、构建信息和同视角图片。首次源码构建含依赖获取约 14 分钟，运行时未证明提速，未重测 SfM 或端到端耗时。下一步单独固定高斯加权采样，继续检查剩余波动。[基线](https://github.com/sakorman/web-scan/commit/0197599) · [完整结果与复现](docs/LOADER-ORDER.md)

## 2026-10-20

### 记录实际训练器与种子 · [0197599](https://github.com/sakorman/web-scan/commit/0197599)

- 修复自定义 Brush 也被硬编码为 `0.3.0` 的报告问题；每次记录 CLI 自报版本、可执行文件 SHA-256、读取耗时，并显式传入原有种子 42。版本无法读取时记为未知，历史报告不补造字段。
- 查到图像加载队列和加权采样存在 CLI 种子未统一约束的来源，报告明确不保证确定性。本轮未修改训练器，未把短训练波动当作优化收益。
- 四次固定相机训练、两次冷 SfM 完整任务和下载校验通过；新版标识读取约 61–70 ms。114 项后端、18 项前端测试、类型检查及构建通过，浏览器加载和拖动漫游正常。下一步分别验证训练图像顺序与增点采样。[基线](https://github.com/sakorman/web-scan/commit/e600bfe) · [实测与限制](docs/ENGINE-IDENTITY.md)

### 增强尺度约束实验（未采用） · [e600bfe](https://github.com/sakorman/web-scan/commit/e600bfe)

- 固定两组照片的相机、3000 步 / 512 像素与 15 万高斯预算，将尺度损失权重从 `1e-8` 提到 `1e-6`，各重复两次，共八次真实训练。
- office 平均 PSNR / SSIM 提高，pipes 一升一降且均值未改善；最长轴尺度也未一致缩小，因此不调整默认参数。约半秒的平均耗时差受进程轮询粒度影响，未作为提速收益。
- 八个模型的完整 SH3、评估集合与参考图校验通过，浏览器加载及拖动漫游正常；仍有拉丝和细节缺失。本轮使用缓存几何，未重新测量 SfM 和端到端耗时。下一步优先检查训练采样与增点顺序的波动。[基线](https://github.com/sakorman/web-scan/commit/2a9cdba) · [完整记录及同视角图片](docs/SCALE-LOSS.md)

### 固定 Mapper 种子实验（未采用） · [2a9cdba](https://github.com/sakorman/web-scan/commit/2a9cdba)

- 两组真实照片各三次前后对照，十二次均完整定位。候选固定 Mapper / Triangulator 种子后，相机及稀疏文件各场景三次一致。
- office SfM 均值 8.60 → 12.26 秒，增加约 42.6%，稀疏点也不同；四次短训练没有建立同相机质量收益，因此保留现有默认设置。
- 模型与评估输出完整，浏览器加载和管道房漫游正常。只记录实验，不将不同位姿的分数直接比较为算法收益。后续继续检查相机约束、覆盖与训练调度。[基线](https://github.com/sakorman/web-scan/commit/43d5895) · [代价与复现](docs/MAPPER-SEED.md)

## 2026-10-19

### 固定两视图几何验证种子 · [43d5895](https://github.com/sakorman/web-scan/commit/43d5895)

- 仅将两视图 RANSAC 的随机种子固定为 42，保留原有阈值和并行特征流程，训练报告记录 `matching_seed`。
- 两组真实照片各三次前后对照：原版每场景三种完整两视图记录，候选各一种，十二次均完整定位。office 后续相机结果仍有差异，未声称完整 SfM 或 GPU 训练确定性。
- TUM 96帧同镜头SfM、两组新重建与一次缓存复用通过；107项后端、18项前端测试、类型检查及构建通过。本轮改善重复性，不将时间差或短训练分数作为质量/速度提升。后续继续检查 Mapper 与训练调度。[基线](https://github.com/sakorman/web-scan/commit/1972308) · [测量与限制](docs/SFM-SEED.md)

### 固定位姿流程的图像顺序 · [1972308](https://github.com/sakorman/web-scan/commit/1972308)

- 查明相同照片的 SIFT 特征相同，但并行完成顺序会改变图像 ID。改为先按采集名登记照片与相机，再保留 4 线程特征提取；焦距先验和相机策略不变。
- 两场景原版/新版各三次、共十二次 SfM：原版每场景出现三种 ID 排列，新版始终一种；本轮均完整定位，没有据此宣称注册率或画质提高。几何验证与训练仍有波动。
- 两组新重建及一次缓存复用通过，107 项后端、18 项前端测试、类型检查与构建通过。新增登记有少量开销，旧模型与照片保留，旧位姿缓存按实现版本自动隔离。[基线](https://github.com/sakorman/web-scan/commit/577874d) · [证据、代价与后续问题](docs/SFM-ORDER.md)

### 连续桌面实拍示例 · [577874d](https://github.com/sakorman/web-scan/commit/577874d)

- 增加 TUM RGB-D freiburg1_desk 示例：从 613 张 RGB 中按时间顺序均匀选择 96 帧，保持 640×480，完整性校验后才可导入；不使用深度、原始标定或真值位姿。
- 示例面板按数据集显示真实作者与许可，桌面三列、手机面板内滚动。ETH3D 两组准备命令及来源保持兼容。
- TUM 同镜头模式定位 96/96，3000 步 / 512 像素任务耗时 80.89 秒，生成 72,150 个高斯；完整 SH3 与下载字节校验通过。这是扩展数据基准，不是不同场景之间的算法提速比较。
- 两组 ETH3D 也完成真实重建。pipes 自动模式首次为 11/14，同字节输入单独重算为 14/14，记录波动并保留首次成绩；后续继续检查定位稳定性。
- 105 项后端、18 项前端测试、类型检查和构建通过，浏览器导入、漫游、原照片对照及下载面板验证通过。小字、线缆和轨迹外区域仍有缺失。[采样、完整实测与截图](docs/TUM-DESK.md)

## 2026-10-16

### 提前结束增点实验（未采用） · [305eb5b](https://github.com/sakorman/web-scan/commit/305eb5b)

- 固定两组公开照片的相机、3000 步、512 像素和 15 万高斯预算，对 80% / 50% 增点结束时间各重复两次，共八次真实训练。
- 50% 的实际高斯约减半，耗时少约 1 秒，但两场景平均 PSNR / SSIM 均下降，未通过画质要求；默认保持 80%。不把不同点数的短时差当作相同质量提速。
- 完整 SH3、评估图片集合与参考摘要验证通过，补充同视角评分和浏览器漫游观察。本轮只记录实验；下一步优先检查更密集实拍覆盖、位姿与曝光一致性。[基线](https://github.com/sakorman/web-scan/commit/8d47231) · [结果与复现](docs/GROWTH-STOP.md)

### 提高网页预览精度 · [8d47231](https://github.com/sakorman/web-scan/commit/8d47231)

- 模型加载后，中间累加缓冲也使用扩展格式，减少再次量化带来的误差；已有模型刷新页面即可生效，训练参数与下载文件不变。
- 固定两组模型、相机、512 像素画幅和正式背景，六个留出视角的 PSNR / SSIM 均提高。pipes 平均 PSNR 16.235 → 16.683 dB，office 19.742 → 20.071 dB；这是网页预览评分。
- 静止相机下的中间纹理容量分别增加约 4.59 / 3.56 MiB，未验证真实手机峰值。未采用像素误差略升的滤波调整。
- 两组真实照片重建与下载、99 项后端和 18 项前端测试、类型检查及构建通过；正式页面拖动漫游正常。下一步检查更密集采集与不同分辨率的预览代价。[基线](https://github.com/sakorman/web-scan/commit/b9bff48) · [同视角对照与复现](docs/VIEWER-PRECISION.md)

## 2026-10-15

### 拒绝不完整模型输出 · [b9bff48](https://github.com/sakorman/web-scan/commit/b9bff48)

- 复现并修复空 PLY、残缺高阶颜色和非有限球谐系数被接受的问题。模型发布前检查完整颜色字段，Brush 输出要求 SH3；失败时保留原始模型与中间文件。
- 两组真实照片完成冷 SfM、1000 步 Metal 训练和下载验证；同一训练输出经新旧转换器生成的 PLY / splat 逐字节一致。99 项后端、18 项前端测试与构建通过，浏览器模型加载和拖动正常。
- 较大历史模型的新增读取校验开销约 20–30 ms，不改变训练参数。下一步继续核对采集覆盖及同视角渲染一致性。[基线提交](https://github.com/sakorman/web-scan/commit/f56c7b4) · [复现、成本与截图](docs/PLY-VALIDATION.md)

### 统一变更记录 · [f56c7b4](https://github.com/sakorman/web-scan/commit/f56c7b4)

- 新增本文件，补齐项目建立以来的功能、修复、性能改进与未采用实验；README 增加入口。
- 后续每轮记录改动原因、采用或放弃的方案、验证结果、代价与下一步，并链接详细报告及对应提交。只有状态检查且没有新结果时不追加重复条目。
- 本轮仅整理文档，检查本地链接与历史提交引用，不重复运行重建实验。

### 示例归档单次读取 · [8937a2b](https://github.com/sakorman/web-scan/commit/8937a2b)

- 解决逐张读取照片反复解压 7z 的等待，改为单次流式读取；完整处理并确认解压成功后才发布示例。错误归档或读取中断时保留旧文件。
- pipes 准备耗时 54.87 → 5.54 秒，office 183.94 → 11.25 秒；40 张 JPEG 和来源清单逐字节一致。每组各一次，未清理系统文件缓存，数字只覆盖归档准备。
- 两组新准备照片完成冷 SfM、1000 步 Metal 训练及下载校验，定位分别为 14/14 和 26/26；86 项后端、18 项前端测试及构建通过。
- 未调整训练参数；真实采集覆盖与细节收敛仍需继续改进。[测量、渲染与复现](docs/SAMPLE-PREPARATION.md)

### 保留照片焦距先验 · [d0592cc](https://github.com/sakorman/web-scan/commit/d0592cc)

- 修复导入和示例准备丢失 EXIF 等效焦距的问题。只保留有效焦距，方向校正、像素处理和去重规则不变；无效或缺失字段按无先验处理。
- 两组官方照片均为 20 mm，COLMAP 正确识别全部 40 张照片的先验。四次完整位姿求解与短训练、76 项后端测试通过。
- 短训练成绩有升有降，不能据此宣称普遍画质收益。旧采集里已丢失的焦距无法恢复，需要重新导入原照片。[验证与限制](docs/FOCAL-PRIOR.md)

## 2026-10-14

### 重复对照与增点间隔实验 · [61b2d9a](https://github.com/sakorman/web-scan/commit/61b2d9a)

- 基准脚本支持重复次数、分辨率、交错执行顺序、适配器源码快照和均值/范围汇总，拒绝缺失、重复或配置不一致的运行。
- 两场景固定相机、3000 步、512 像素、15 万高斯预算，对 100/50 步增点间隔各重复两次，共八次真实训练。另完成 500 步命令行验收，64 项后端测试通过。
- **未采用 50 步增点间隔**：点数约增加 5–7 倍，耗时约增加 39%，未同时获得稳定画质收益。默认保持 100 步，后续继续按重复实验判断参数。[完整对照](docs/REFINEMENT.md)

### 评测输出完整性 · [8c4db08](https://github.com/sakorman/web-scan/commit/8c4db08)

- 修复训练器评测失败仍被发布为成功，以及两份结果同时缺图仍可参与比较的问题。
- 发布前检查最终步数、完整评估视图、PNG 解码/尺寸与有限指标；对照时校验相机、参考照片和图像摘要。失败保留原始模型供排查。
- 57 项后端测试、两组留出模式和一组全照片模式真实训练通过，历史完整成绩复核后不变。本轮改善结果可信度，未改变训练算法。[验证记录](docs/EVALUATION.md)

## 2026-10-13

### 查看器按需绘制 · [e2ebf38](https://github.com/sakorman/web-scan/commit/e2ebf38)

- 模型静止、原照片覆盖或页面隐藏时暂停重复绘制；拖动、缩放、窗口变化及异步排序后再更新。
- 静止观察 75 秒、原照片对照 105 秒均无额外绘制；同视角模型区域截图逐像素一致。18 项前端测试、构建和两组真实照片短训练通过，浏览器检查拖动、阻尼停止、视角切换及手机布局。
- 降低闲置绘制开销，未测得训练提速或整机功耗收益。[测量与截图](docs/VIEWER-PERFORMANCE.md)

### 文档整理 · [5063bdb](https://github.com/sakorman/web-scan/commit/5063bdb)

- 精简 README、测试与性能文档，围绕功能、使用方式和真实结果说明现状；保留依赖署名、许可及实验限制。
- 仅调整文档，不将其记作重建性能或画质改进。

### 训练进度与导出清理 · [b603dba](https://github.com/sakorman/web-scan/commit/b603dba)

- 读取实际训练日志显示步数和高斯数，首次中间 PLY 写出前即可更新进度；每次最多读取 64 KiB。
- 最终模型验证并转换成功后，只清理本次任务的较早 PLY。两组基线的导出留存空间减少 81.6%/82.7%，最终模型字节不变。
- **未采用仅在最后导出的策略**：四次长训练中速度差仅 1.3%–3.6%，pipes 一次同条件对照出现画质下降。保留每 500 步导出，不据此宣称训练加速。
- 42 项后端测试及真实 API 短训练、进度显示、下载校验通过。后续需继续检查固定种子下训练输入顺序与成绩波动。[完整实验与取舍](docs/ITERATIONS.md)

### 简化视角操作 · [ef8165f](https://github.com/sakorman/web-scan/commit/ef8165f)

- 移除画面上的方向按钮和悬浮操作提示，直接拖动调整视角，保留环绕、漫游和重置入口。
- 仅调整交互，不改变重建模型。后续查看器回归覆盖拖动与漫游操作。[交互验证](docs/VIEWER-PERFORMANCE.md)

## 2026-10-12

### 位姿、完整 PLY 与照片对照 · [3d40af5](https://github.com/sakorman/web-scan/commit/3d40af5)

- 预览改为读取完整 SH3 PLY；新增按真实相机内参、位姿和画幅查看模型与原照片、历史模型和质量报告。
- 增加特征预算与 guided matching，提供同镜头模式；新增分辨率和训练档位，区分全照片最终模型与留出评测。
- pipes 定位由此前 11/14 达到 14/14，office 26/26；多个参数同时调整，未将收益归因于单个参数。固定相机的快速/精细对照中，两场景 SSIM 提高，但 office PSNR 略降且耗时增加。
- 34 项后端、12 项前端测试与构建通过，桌面/手机视角对照、漫游、历史链接和下载通过浏览器验证。采集轨迹外仍可能出现空洞与拉丝。[同条件评分及限制](docs/QUALITY.md)

### 公开照片示例 · [e14786b](https://github.com/sakorman/web-scan/commit/e14786b)

- 示例面板新增 ETH3D office 26 张、pipes 14 张实拍照片，展示来源、作者和许可；校准场景归入调试选项。
- 示例完整性与 SHA-256 校验通过后才允许导入；修复空目录被当作可用示例的问题。
- pipes 完成实际导入、训练及 PLY 下载，首次定位 11/14，模型仍粗且有缺失视角。30 项后端、8 项前端测试、构建及桌面/手机面板验证通过。[实测与截图](docs/QA.md)

### 上传并发与 SfM 复用 · [cea80ce](https://github.com/sakorman/web-scan/commit/cea80ce)

- 照片/视频帧采用最多 3 路并发上传与有界队列，按原始帧序恢复顺序；失败后保留可恢复内容。
- 相同冻结采集重复重建时，校验并复用位姿、稀疏几何及去畸变照片。缓存缺失、损坏或求解版本变化时重新计算。
- office 相同 1000 步任务首次 16.76 秒、复用 7.12 秒，SfM 阶段 8.60 → 0.034 秒；这是同一采集的缓存收益。25 项后端、8 项前端测试、构建和浏览器视频导入验证通过。[计时范围与缓存规则](docs/PERFORMANCE.md)

## 2026-10-10

### 采集详情页 · [f60b60f](https://github.com/sakorman/web-scan/commit/f60b60f)

- 采集优先展示照片计数、12 张门槛、相机与照片/视频导入，完成训练后进入模型工作台。项目链接可刷新恢复，删除只隐藏项目并保留本地文件。
- 浏览器导入 12 秒视频得到 12 张不同照片；26 张 office 照片完成采集、提交和短训练。20 项后端、5 项前端测试与构建通过；手机摄像头授权仍待实机测试。[回归记录](docs/QA.md)

### 模型下载 · [ba5a502](https://github.com/sakorman/web-scan/commit/ba5a502)

- 桌面与手机均增加可见下载入口，显示 PLY、splat、相机和报告的大小；文件名包含项目与任务编号，支持 HTTP Range。
- office PLY 11,854,178 字节、splat 1,607,136 字节的实际下载与磁盘摘要一致；17 项后端测试、前端构建及手机入口验证通过。[下载验证](docs/QA.md)

### 一屏工作台 · [2cc0dc1](https://github.com/sakorman/web-scan/commit/2cc0dc1)

- 模型、照片缩略条、参数和状态放入紧凑工作台，照片全集、日志、帮助与下载放入独立面板；项目分页，手机设置按需展开。
- 浏览器检查 1440×900、1280×720 和 390×844，无主页面溢出，并验证面板、项目切换、训练取消及重新提交。[布局与检查](docs/QA.md)

### 蓝色主题 · [1b156a5](https://github.com/sakorman/web-scan/commit/1b156a5)

- 界面配色改为蓝色，重新截取实际运行页面；桌面和 390 像素布局、前端构建通过。[界面约定](docs/UI-DESIGN.md)

### 状态修复与实测文档 · [b37257c](https://github.com/sakorman/web-scan/commit/b37257c)

- 修复恢复上传时参数丢失、漫游重置切换模式、项目列表状态滞后、过期请求覆盖当前项目，以及非有限元数据导致读取失败的问题。
- 补充真实截图与重建限制；office 26 张输入定位 25 张，3000 步任务 42.83 秒。14 项后端、4 项前端测试、构建和浏览器操作回归通过。[当轮结果](docs/QA.md)

### 初始版本 · [29d25fc](https://github.com/sakorman/web-scan/commit/29d25fc)

- 建立本地照片采集、上传恢复、项目管理、持久化任务、COLMAP 位姿求解、Brush GPU / PyTorch CPU 训练、模型预览与导出流程。
- 提供本地启动方式、依赖许可与架构文档；CUDA 后端和真实手机采集仍有待补充验证。[项目架构](docs/ARCHITECTURE.md)
