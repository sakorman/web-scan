# 中间全局 BA 容差 `5e-5` 叠加末轮精确平差（已采用）

结合 [Round 7–8 对照](BA-TOLERANCE.md) 的现象：在 COLMAP 增量建图阶段，`Retriangulation and Global bundle adjustment` 会随着已注册图像按 `1.1×` 比例增长多次触发（`TUM desk` 上触发 `31` 次，占建图阶段约 `75%` 耗时），而 `IncrementalPipelineOptions.ba_global_function_tolerance` 默认为 `0.0`（关闭相对代价值早停）。若仅将 `ba_global_function_tolerance` 提高到 `1e-4` 不作收口，会在 14 照 `pipes` 上导致外围焦距偏移 `0.64–0.67 px`。

本轮将中间全局 BA 容差收紧为 `5e-5`，并在 `estimate_scene` 选定最终模型、去畸变之前，调用一次 `pycolmap.bundle_adjustment` 执行 `function_tolerance=0.0`（`max_num_iterations=50`、`min_num_residuals_for_cpu_multi_threading=10000`、`num_threads=match_map_threads()`）的精确收口，实现密集场景显著提速与稀疏焦距精度兼得。

## 实验配置与测试口径

- 硬件与软件：Apple M5（10 核：4P + 6E，32 GiB）、macOS、`pycolmap 3.13.0`（无 CUDA）、Brush `0.3.0`（`3,000` 步 / `512` 长边 / `150,000` 上限 / `brush_app_fused`）。
- 对照设计：基线为 Round 2 默认配置（CPU SIFT `4` 线程、匹配/建图 `8` 线程、BA 多线程门槛 `10,000`、`ba_global_function_tolerance=0.0`、`guided_matching=True`）；三场景 `pipes` / `office` / `TUM desk` 各做 `0-3` 四次独立冷启动 ABBA 对照（独立 `sfm/` 目录、随机种子 `42`、串行 Metal GPU、原始域 `compare_raw_quality.py` 512 长边评分）。

## 实测结果（`.data/benchmarks/ba-tol5e5-polish-20261216/summary.json`）

### SfM 求姿、真值轨迹与内存

| 场景 | 方案 | 注册 / 稀疏点 | 增量建图 (s) | 完整 SfM 两次均值 (s) | 重投影误差 (px) | 独立焦距区间 (px) | 峰值 RSS 均值 (MiB) | TUM ATE (`RMSE / rot_med`) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `pipes` | 基线 (`0.0`) | `14/14` / `1,961` | `0.67, 0.65` | `5.77` (`5.76, 5.79`) | `0.84447 / 0.84476` | `840.31–922.08` | `4,362` | `—` |
| `pipes` | 候选 (`5e-5 + polish`) | `14/14` / `1,961` | `0.62, 0.62` | `5.74` (`5.72, 5.77`) | `0.84475` | `840.31–922.04` | `4,272` | `—` |
| `office` | 基线 (`0.0`) | `26/26` / `2,552, 2,520` | `1.18, 1.36` | `8.92` (`8.77, 9.06`) | `0.88601 / 0.89529` | `787.24–934.48` | `2,651` | `—` |
| `office` | 候选 (`5e-5 + polish`) | `26/26` / `2,554, 2,520` | `1.11, 1.15` | `8.85` (`8.81, 8.90`) | `0.88395 / 0.89398` | `785.78–936.34` | `2,577` | `—` |
| `tum_desk` | 基线 (`0.0`) | `96/96` / `16,345` | `24.99, 25.86` | `45.33` (`44.78, 45.89`) | `1.10342` | `520.12–581.85` | `2,419` | `2.438 cm / 1.321°` |
| `tum_desk` | 候选 (`5e-5 + polish`) | `96/96` / `16,340` | `17.30, 19.07` | `39.55` (`38.16, 40.94`) | `1.10348` | `521.02–592.99` | `2,484` | `2.441 cm / 1.305°` |

注：`pipes` `0-baseline` 与 `1-candidate` 各相机焦距最大差仅为 `0.05377 px`；`tum_desk` 96 帧中心 RMSE 差异 `+0.026 mm`（`P90` `3.3831 → 3.3859 cm`），旋转中位从 `1.3209°` 改善至 `1.3050°`（`P90` `1.9985° → 1.9902°`），完整 SfM 平均缩短 `5.78 s`（`−12.8%`），端到端平均由 `69.66 s` 降至 `64.20 s`。

### 512 原始域下游 3DGS 留出画质

| 场景 | 配对 | 基线 (PSNR / SSIM) | 候选 (PSNR / SSIM) | 差值 ΔPSNR / ΔSSIM |
| --- | --- | --- | --- | --- |
| `pipes` | `pair1` (0 vs 1) | `18.809 dB / 0.74260` | `17.792 dB / 0.72794` | `−1.017 dB / −0.01466` |
| `pipes` | `pair2` (3 vs 2) | `16.748 dB / 0.71998` | `18.605 dB / 0.73508` | `+1.858 dB / +0.01510` |
| `office` | `pair1` (0 vs 1) | `20.726 dB / 0.85797` | `21.898 dB / 0.86629` | `+1.173 dB / +0.00832` |
| `office` | `pair2` (3 vs 2) | `21.402 dB / 0.86175` | `21.777 dB / 0.86335` | `+0.376 dB / +0.00160` |
| `tum_desk` | `pair1` (0 vs 1) | `22.447 dB / 0.81960` | `22.485 dB / 0.81958` | `+0.038 dB / −0.00002` |
| `tum_desk` | `pair2` (3 vs 2) | `22.414 dB / 0.81880` | `22.648 dB / 0.82134` | `+0.234 dB / +0.00254` |

三场景双轮 ABBA 均值全部为正：`pipes` `+0.420 dB / +0.00022 SSIM`、`office` `+0.774 dB / +0.00496 SSIM`、`TUM desk` `+0.136 dB / +0.00126 SSIM`。

![pipes / office / TUM desk 同视角对比](screenshots/ba-tol5e5-polish.jpg)

## 代价、局限与后续验证

- 收益主要来自触发数十次全局 BA 的较密集序列（如 96 帧 `TUM desk` 节省 `5.78 s`）；小场景 `pipes` / `office` 仅略微缩短 `0.03–0.07 s`，主要耗时仍在于 4 线程 CPU SIFT 提取（`65%–71%`）。
- 该方案假定中间 BA 的微小提前停止不会改变关键增量注册分支；`estimate_scene` 仍在全部注册和相机选择完成后以精确容差 `0.0` 执行末轮收口并更新重投影误差报告。

参考实现：[COLMAP IncrementalPipelineOptions](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h) 与 [bundle_adjustment](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/estimators/bundle_adjustment.h)（BSD-3-Clause）。
