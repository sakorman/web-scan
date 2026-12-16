# 关闭 COLMAP 引导匹配对照（不采用）

在 Round 2 基线（8 线程匹配/建图、`ba_min_num_residuals_for_cpu_multi_threading=10000`）基础上，仅将 `pycolmap.match_exhaustive` 的 `guided_matching` 从现行 `True` 改为 COLMAP 3.13.0 默认 `False`，检验能否缩减稠密场景匹配与增量建图耗时而不损失注册率与位姿精度。

## 实验配置

- 硬件与版本：Apple M5、`pycolmap 3.13.0`（无 CUDA）、Brush `0.3.0`（`3,000` 步 / `512` 长边 `brush_app_fused`）。
- 对照口径：所有运行固定 4 线程 SIFT 提取、8 线程匹配与建图、随机种子 42、完整冷启动独立 `sfm/` 目录；`pipes` 为 `0-3` 四次 ABBA（因候选漏图导致留出集不同，`compare_raw_quality` 按预期拒绝跨视角对比），`office` 与 `TUM desk` 各一次基线/候选直比验证覆盖与轨迹误差。

## 实测结果（`.data/benchmarks/guided-matching-off-20261216/`）

| 场景 | 方案 (`guided_matching`) | 注册视图 (失败视图) | 稀疏点 / 重投影误差 | 提取 / 匹配 / 建图耗时 (s) | 完整 SfM (s) | TUM ATE RMSE / 旋转中位 |
| --- | --- | --- | --- | --- | ---: | --- |
| `pipes` | `True`（两次均值） | `14 / 14` (`[]`) | `1,961 / 0.8445 px` | `3.78 / 0.98 / 0.67` | `5.81` | `—` |
| `pipes` | `False`（两次均值） | `11 / 14` (`DSC_0637/0646/0647`) | `909 / 0.6615 px` | `3.77 / 0.37 / 0.44` | `5.50` | `—` |
| `office` | `True` | `26 / 26` (`[]`) | `2,520 / 0.8942 px` | `6.30 / 0.70 / 1.31` | `8.89` | `—` |
| `office` | `False` | `26 / 26` (`[]`) | `1,556 / 0.7336 px` | `6.29 / 0.41 / 0.70` | `7.96` | `—` |
| `tum_desk` | `True` | `96 / 96` (`[]`) | `16,345 / 1.1050 px` | `4.89 / 12.59 / 24.60` | `44.32` | `2.3963 cm / 1.3502°` |
| `tum_desk` | `False` | `96 / 96` (`[]`) | `10,828 / 0.8837 px` | `4.84 / 5.60 / 11.63` | `24.19` | `2.4634 cm / 1.2889°` |

## 结论与取舍

1. **稀疏宽基线不可接受的定位回退**：`guided_matching=False` 使 `pipes` 两轮均稳定漏定位 `DSC_0637.jpg`、`DSC_0646.jpg`、`DSC_0647.jpg`（定位率 `14/14 → 11/14`，稀疏点骤减 `53.6%`），触及不可退化红线；下游 3DGS 点数也从 `11,762` 降至 `4,859`，且 `compare_raw_quality` 核验留出视角集合不一致。
2. **稠密序列的瓶颈定位**：在 96 帧 `TUM desk` 上，关闭 `guided_matching` 将匹配耗时由 `12.59 s` 降至 `5.60 s`（`−55.5%`）、建图耗时由 `24.60 s` 降至 `11.63 s`（`−52.7%`）、总 SfM 耗时缩短 `45.4%`，但稀疏点由 `16,345` 减至 `10,828` 且中心定位 RMSE 从 `2.3963 cm` 升至 `2.4634 cm`（`P90` `3.404 → 3.604 cm`）。这说明 `guided_matching=True` 在当前管线中承担了保证稀疏场景全注册和稠密三维点密度的关键作用，不能直接全局关闭；默认保持 `guided_matching=True`。

参考实现：[COLMAP FeatureMatchingOptions](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/types.h)（BSD-3-Clause）。
