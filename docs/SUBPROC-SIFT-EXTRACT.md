# 第 17 轮：独立子进程隔离 6 线程 CPU SIFT 特征提取（已采用）

- 日期：2026-12-17
- 对比基线：`b08b7ee`（同进程内执行 `extract_features(num_threads=4)` + `match_exhaustive(num_threads=8, guided_matching=True)` + `incremental_mapping(..., ba_global_function_tolerance=5e-5)` + 末轮精确 `bundle_adjustment`，`OMP_NUM_THREADS=4`）。
- 问题定位：[第 14 轮](SIFT-THREADS-20261217.md)已证实将 `extract_features` 调至 `6` 线程可在三场景给出与 `4` 线程逐字节完全相同的 SIFT 关键点与描述子（SHA-256 一致）并提速 `18.4%–22.4%`，但当特征提取与后续匹配、建图处于同一 Python/COLMAP 进程时，提取线程保留的高分辨率图像金字塔内存池不会返还给系统，而是直接叠加后续匹配与去畸变占用，使 `pipes` 完整 SfM 峰值 footprint 由 `4,224` 升至 `5,027 MiB`。
- 方案实现：在 `webscan/reconstruction.py` 新增 `extract_threads()`（限幅为 `min(6, max(4, os.cpu_count() or 4))`）与 `_extract_features_isolated()`，当未复用同镜头特征时，通过短生命周期子进程（`sys.executable -m webscan.reconstruction`）完成 SIFT 提取并退出回收全部金字塔内存后再进入同进程匹配、建图与末轮精确平差；触发 `shared` 同镜头重试时继续通过 `_reuse_retry_features` 直接在 SQLite 复制特征，避免重复启动子进程。
- 参考：[COLMAP 3.13.0 SiftExtraction](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/feature/sift.cc) · [Round 12 提交 `b08b7ee`](https://github.com/sakorman/web-scan/commit/b08b7ee)
- 原始实验目录：`.data/benchmarks/subproc-extract6-20261217/summary.json`。

## 实测结果（三场景各四次 ABBA 冷启动 + 512 长边 / 3,000 步 `brush_app_fused`）

每组按 `baseline → candidate → candidate → baseline` 串行冷启动，`/usr/bin/time -l` 分别统计提取子进程与主进程峰值 footprint（系统最大峰值取两者较大值），3DGS 使用 `scripts/compare_raw_quality.py` 在原始照片 512px 共同有效像素交集评分：

| 场景 | 定位率 | 特征 SHA-256 | 提取均值 (s) | 完整 SfM 均值 (s) | 端到端均值 (s) | 系统最大峰值 footprint (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ETH3D `pipes` (14 张) | 14/14 → 14/14 | `da0fc76bd967` 完全一致 | `3.835 → 3.245`（`−15.4%`） | `5.978 → 5.269`（`−11.9%`） | `17.047 → 16.170`（`−5.1%`） | `4,180.9 → 2,925.9`（`−1,255.0 MiB`） |
| ETH3D `office` (26 张) | 26/26 → 26/26 | `800fa43a97ed` 完全一致 | `6.637 → 5.392`（`−18.8%`） | `9.272 → 7.914`（`−14.6%`） | `21.052 → 19.831`（`−5.8%`） | `2,626.3 → 2,932.9`（`+306.6 MiB`，匹配建图降至 `925.5`） |
| TUM `desk` (96 帧) | 96/96 → 96/96 | `0f9f61f5bf53` 完全一致 | `5.049 → 3.954`（`−21.7%`） | `39.299 → 37.389`（`−4.9%`） | `63.427 → 61.460`（`−3.1%`） | `2,441.3 → 2,537.9`（提取子进程仅 `562.3`） |

### 轨迹与 512px 原始域 3DGS 留出对照

- **TUM `freiburg1_desk` Sim3 轨迹对齐（96 帧，独立真值 `groundtruth.txt`）**：全部 4 次冷启动均给出与基线 4 位小数完全一致的结果——中心 RMSE `2.4410 cm`、p90 `3.3859 cm`、旋转误差中位数 `1.3050°`、p90 `1.9902°`。
- **512 长边原始域 3DGS 双轮均值**：`pipes` `−0.333 dB / −0.00586 SSIM`（注：基线两轮自身在 `19.052` 与 `17.962 dB` 间波动 `1.09 dB`，而两方案 SIFT 关键点与描述子完全逐字节一致，差异源于 8 线程 RANSAC/BA 与 Metal 原子累加方差）；`office` `−0.002 dB / +0.00084 SSIM`；`TUM desk` `+0.083 dB / −0.00031 SSIM`。

## 结论、代价与局限

1. **采用并合入产品路径**：子进程隔离 6 线程 CPU SIFT 提取在不改变任何特征内容与轨迹精度的前提下，在三类场景同时缩短完整 SfM 耗时 `4.9%–14.6%`，并将最耗内存的 1600px `pipes` 系统最高峰值 footprint 从 `4,180.9 MiB` 压降至 `2,925.9 MiB`（降幅 `1.25 GiB`）。
2. **代价**：每次冷启动新增约 `0.15–0.20 s` 的 Python 与 `pycolmap` 子进程启动开销（已计入上述实测总耗时）；`office` 提取子进程瞬时峰值为 `2,932.9 MiB`，略高于原 4 线程同进程均值 `2,626.3 MiB`，但全流程最高占用仍控制在 `2.94 GiB` 以内。
3. **验证回归**：主工作区 `PYTHONPATH=. .venv/bin/pytest -q` `409 passed, 1 skipped`、前端 `28 passed`、`npm run build` 通过；同步工作树 `404 passed, 1 skipped`、前端 `25 passed`、`npm run build` 通过；实测 `estimate_scene` 在 `.samples/eth3d-pipes` `5.213 s` 完成 `14/14` 注册与 `1,961` 稀疏点恢复。
