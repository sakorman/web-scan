# 全局 BA 代价收敛容差 `ba_global_function_tolerance=1e-4` 对照（不采用）

接续 Round 6，将 COLMAP 增量建图中默认设为 `0.0`（关闭基于相对目标函数变化量的早停）的 `ba_global_function_tolerance` 提高到 `1e-4`（保留 `ba_local_function_tolerance=0.0`），检验能否在维持全注册与精度下加速稠密序列的 31 次全局 BA。

## 实验配置与测试口径

- 硬件与版本：Apple M5（10 核 / 32 GiB）、`pycolmap 3.13.0`（无 CUDA）、Brush `0.3.0`（`3,000` 步 / `512` 长边 `brush_app_fused`）。
- 对照结构：Round 2 设置（4 线程 CPU SIFT 提取、8 线程匹配与建图、`ba_min_num_residuals_for_cpu_multi_threading=10000`、`guided_matching=True`）作为基线（`tol=0.0`），三场景 `pipes` / `office` / `TUM desk` 各执行 `0-3` 四次冷启动 ABBA（独立 `sfm/`、随机种子 42、串行 Metal GPU、原始域 `compare_raw_quality.py` 512 评分）。

## 实测结果（`.data/benchmarks/ba-tol1e4-20261216/summary.json`）

| 场景 | 方案 (`tol`) | 注册 / 稀疏点 | 增量建图耗时 (s) | 完整 SfM (s) | TUM ATE RMSE / 旋转中位 | 512 原始域留出 ΔPSNR / ΔSSIM |
| --- | --- | --- | ---: | ---: | --- | --- |
| `pipes` | `0.0` (0,3) | `14/14` / `1,961` | `0.68, 0.65` | `5.72, 5.78` | `—` | `17.812, 18.818 dB` / `0.73888, 0.74178` |
| `pipes` | `1e-4` (1,2) | `14/14` / `1,962` | `0.61, 0.61` | `5.74, 5.72` | `—` | `−0.470 / −0.862 dB`, `−0.01095 / −0.00526` |
| `office` | `0.0` (0,3) | `26/26` / `2,541–2,544` | `1.24, 1.50` | `8.86, 9.26` | `—` | `20.303, 21.051 dB` / `0.84980, 0.86025` |
| `office` | `1e-4` (1,2) | `26/26` / `2,542, 2,520` | `1.22, 1.29` | `8.89, 8.91` | `—` | `+0.137 / +1.142 dB`, `+0.00797 / +0.00604` |
| `tum_desk` | `0.0` (0,3) | `96/96` / `16,347–16,348` | `22.95, 23.97` | `42.85, 43.70` | `2.381 cm / 1.349°` | `22.354, 22.443 dB` / `0.81781, 0.81853` |
| `tum_desk` | `1e-4` (1,2) | `96/96` / `16,352–16,354` | `17.08, 16.98` | `38.01, 36.98` | `2.399 cm / 1.336°` | `+0.152 / +0.078 dB`, `+0.00186 / +0.00116` |

## 分析与结论

1. **稠密序列加速显著且无质量下降**：`TUM desk` 增量建图均值由 `23.46 s` 降至 `17.03 s`（`−27.4%`），完整 SfM 由 `43.27 s` 降至 `37.50 s`（`−5.78 s`, `−13.4%`），端到端缩短 `5.60 s`；TUM 轨迹旋转中位微降至 `1.336°`，两组 3DGS 原始域留出全部小幅提升（`+0.152 / +0.078 dB`）。`office` 两组同样为正（`+0.137 / +1.142 dB`、`+0.00797 / +0.00604 SSIM`）。
2. **稀疏小场景的焦距与质量回退**：在 14 照 `pipes` 上，`ba_global_function_tolerance=1e-4` 仅节省 `0.06 s` 建图时间，但外围视角 `DSC_0646/0647` 独立焦距相对 `0.0` 偏移 `0.637–0.668 px`；`pipes` 两组 ABBA 配对全部负向（`pair1 −0.470 dB / −0.01095 SSIM`，其中 `DSC_0642 −0.02707 SSIM`；`pair2 −0.862 dB / −0.00526 SSIM`）。此外，独立探针中 `ba_global_function_tolerance=1e-5` 仍造成 `pipes` 焦距偏移 `3.6 px`（`843.9 vs 840.3 px`），而若额外追加 `ba_local_function_tolerance=1e-4` 会使 `TUM desk` 最大焦距由 `594.4` 缩至 `580.4 px` 且 RMSE 升至 `2.421 cm`。
3. 按“全基准场景无退化”准入原则，不将通用 `ba_global_function_tolerance=1e-4` 直接接入默认管线。后续可检验仅对中间步早停并在末轮补一次 `function_tolerance=0.0` 全局平差（`bundle_adjustment`）是否兼顾 `pipes` 焦距精度与 `TUM` 加速。

## 后续补跑：`tol=1e-4` + 末轮精确 `bundle_adjustment`（Round 8，仍未采用）

在 `.data/benchmarks/ba-tol1e4-polish-20261216/summary.json` 对“增量阶段 `ba_global_function_tolerance=1e-4` + 选定模型后单次 `pycolmap.bundle_adjustment(function_tolerance=0.0, max_num_iterations=50)`”执行四次冷启动 ABBA 对照：

- `pipes` 焦距精确收敛回 `[840.316, 922.092]`（基线 `[840.311, 922.040]`），SfM `5.74 → 5.73 s`，512 原始域 3DGS `pair1 +1.490 dB / +0.02599 SSIM`、`pair2 +2.252 dB / +0.02081 SSIM`。
- `tum_desk` 完整 SfM 从 `43.94 s` 降至 `37.43 s`（`−6.51 s`, `−14.8%`），旋转中位从 `1.348°` 改善至 `1.298°`，3DGS 保持 `+0.156 / +0.044 dB`，但中心 RMSE 由 `2.394 cm` 微增至 `2.424 cm`。
- `office` 完整 SfM 从 `8.91 s` 降至 `8.74 s`（建图 `1.31 → 1.10 s`），但两轮配对的 `DSC_0219` 均出现斜向前景拉丝（见 `screenshots/ba-tol-polish-office.jpg`），导致 `pair1 −1.218 dB / −0.00533 SSIM`、`pair2 −0.466 dB / +0.00417 SSIM`。因未满足全场景无退化且前景拉丝尚属 3DGS 尺度控制瓶颈，暂不采用。

![office DSC_0219 对比](screenshots/ba-tol-polish-office.jpg)

参考实现：[COLMAP IncrementalPipelineOptions](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/controllers/incremental_pipeline.h)（BSD-3-Clause）。
