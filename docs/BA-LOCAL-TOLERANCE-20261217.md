# 第 15 轮：增量局部 BA 收敛容差 `ba_local_function_tolerance=1e-4` 实测（未采用）

- 日期：2026-12-17
- 对比基线：`b08b7ee`（SIFT 提取 `4` 线程，匹配与建图 `8` 线程，`ba_min_num_residuals_for_cpu_multi_threading=10000`，`ba_global_function_tolerance=5e-5`，选定最佳模型后执行精确 `bundle_adjustment(function_tolerance=0.0, max_num_iterations=50)`，进程内 `OMP_NUM_THREADS=4`）。
- 候选改动：仅在 `incremental_mapping` 中额外设置 `ba_local_function_tolerance=1e-4`（基线默认为 `0.0`），末轮精确全局平差与所有其余参数保持不变。
- 依据：[COLMAP 3.13.0 IncrementalPipelineOptions](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h) 与 [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)。
- 原始实验目录：`.data/benchmarks/ba-local-tol1e4-20261217/summary.json`。

## 实测结果（三场景各四次 ABBA 冷启动 + 512 长边 / 3,000 步 `brush_app_fused`）

每组按 `baseline → candidate → candidate → baseline` 串行冷启动执行，`pipes` 14 张、`office` 26 张、`TUM freiburg1_desk` 96 张（含 `groundtruth.txt` Sim3 轨迹评估），3DGS 均采用 `scripts/compare_raw_quality.py` 在原始照片 512px 共同有效像素交集评分。

| 场景 | 注册率 | 建图均值 (s) | 完整 SfM 均值 (s) | 端到端均值 (s) | 稀疏点 / 高斯数 | 峰值 footprint (MiB) | 原始域 ΔPSNR (dB) | 原始域 ΔSSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETH3D `pipes` | 14/14 → 14/14 | `0.640 → 0.529` | `5.738 → 5.674` | `15.646 → 15.405` | `1,963 → 1,961` / `11,962.5 → 11,612.5` | `4,216.7 → 4,038.3` | `−0.379`（pair1 `+0.265`, pair2 `−1.022`） | `−0.00192`（`+0.00790`, `−0.01175`） |
| ETH3D `office` | 26/26 → 26/26 | `1.140 → 1.063` | `8.813 → 8.777` | `19.119 → 19.181` | `2,529 → 2,524` / `14,369.5 → 14,528.0` | `2,705.0 → 2,671.1` | `+0.135`（pair1 `−0.325`, pair2 `+0.596`） | `+0.00276`（`−0.00024`, `+0.00576`） |
| TUM `freiburg1_desk` | 96/96 → 96/96 | `16.865 → 15.554` | `37.648 → 36.859` | `61.754 → 60.989` | `16,355 → 16,363` / `71,851.5 → 71,903.5` | `2,235.3 → 2,439.5` | `−0.176`（pair1 `−0.343`, pair2 `−0.008`） | `+0.00081`（`−0.00119`, `+0.00281`） |

TUM `freiburg1_desk` Sim3 轨迹对齐（96 帧全注册）：
- 位置中心 RMSE 均值：`2.4324 → 2.4078 cm`
- 旋转误差中位数均值：`1.3202° → 1.3352°`

## 结论与取舍

虽然 `ba_local_function_tolerance=1e-4` 使 `TUM desk` 建图环节缩减 `1.31 s`（完整 SfM 仅快 `0.79 s` / `2.1%`），但 `TUM desk` 两对原始域留出 PSNR 均轻微下降（`−0.343 / −0.008 dB`）、旋转中位误差略增（`+0.015°`），`pipes` 均值也回落 `−0.379 dB / −0.00192 SSIM`。端到端收益极小且存在跨场景画质退化，**不采用**，维持 `ba_local_function_tolerance=0.0`（COLMAP 默认）与 `ba_global_function_tolerance=5e-5` + 末轮精确收口。
