# 第 19 轮：增量三角化保留二视角轨迹 `ignore_two_view_tracks=False` 与 `first_octave=0` 实测（未采用）

- 日期：2026-12-18
- 对比基线：`c2751ba`（子进程隔离 6 线程 CPU SIFT `first_octave=-1`，匹配与建图 `8` 线程，`ba_global_function_tolerance=5e-5` + 末轮精确平差收口，增量三角化默认 `ignore_two_view_tracks=True`）。
- 参考：[COLMAP 3.13.0 IncrementalTriangulatorOptions](https://github.com/colmap/colmap/blob/3.13.0/src/colmap/sfm/incremental_triangulator.h) 与 [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0)。
- 原始实验目录：
  - `first_octave=0` / 三角化预筛探针：`.data/benchmarks/probe-tri-octave`
  - 冷启动 ABBA + 512px `brush_app_fused`：`.data/benchmarks/tri-keep-two-view-20261218/summary.json`
  - 同组 ABBA SfM 复用至默认精细档 `1024px / 6,000 步` `brush_app`：`.data/benchmarks/tri-keep-two-view-1024-abba-20261218/summary.json`

## 1. `first_octave=0` 特征金字塔探针（立即放弃）

关闭 2× 上采样层（`first_octave=0`）虽令 `tum_desk` 提取降至 `1.082 s`、`5.422 s` 建图完成全定位（`96/96`, `6,588` 点），但稀疏场景严重丢视角：`pipes` 仅定位 `8/14`（`754` 点），`office` 仅定位 `20/26`（`1,113` 点），立即放弃。

## 2. `ignore_two_view_tracks=False` 冷启动 SfM + 512px ABBA

开启 `triangulation: {"ignore_two_view_tracks": False}` 后，三场景保持全定位，稀疏锚点明显增多且平均重投影误差降低，TUM `groundtruth.txt` 96 帧 Sim3 轨迹误差微幅改善；在 512px / 3,000 步 `brush_app_fused` 上 `6/6` 配对 SSIM 提升（`office DSC_0242` 桌腿、箱子与 `pipes` 阀门细节明显改善），但伴随着 512px 高斯点数量放大 `15%–102%`：

| 场景 | 注册率 | 稀疏点数均值 | 重投影误差 (px) | 完整 SfM 均值 (s) | 512 训练 (s) / 高斯数 | 512 原始域 `pair1` / `pair2` ΔPSNR | 512 原始域 ΔSSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pipes` | 14/14 → 14/14 | `1,961 → 4,398` | `0.8449 → 0.7672` | `5.285 → 5.962` | `9.97→12.20` / `11,708→23,652` | `+0.316 / −0.855 dB` | `+0.02966 / +0.01234` |
| `office` | 26/26 → 26/26 | `2,532 → 4,496` | `0.8783 → 0.7718` | `7.835 → 8.050` | `10.61→12.46` / `14,560→24,163` | `+0.166 / +0.253 dB` | `+0.02294 / +0.01608` |
| `tum_desk` | 96/96 → 96/96 | `16,348 → 20,716` | `1.1038 → 0.9961` | `38.453 → 39.501` | `24.15→26.14` / `71,651→82,464` | `+0.337 / +0.108 dB` | `+0.00329 / +0.00297` |

TUM `freiburg1_desk` Sim3 轨迹精度（96 帧真值对齐）：中心 RMSE均值 `2.4367 → 2.3901 cm`，旋转误差中位均值 `1.3136° → 1.2968°`。

![512px pair1 同机位对照：参考图 | baseline (ign2=T) | candidate (ign2=F)](screenshots/round19-two-view-tracks.jpg)

## 3. 默认精细档 `1024px / 6,000 步`（`brush_app`）ABBA 复核

直接复用上述 4 组冷启动 ABBA SfM 结果跑完默认 `1024px / 6,000 步 / 15 万上限` 原始域对比（`tum_desk` 512px、`pipes / office` 1024px）：

| 场景 | 1024 训练耗时均值 (s) | 高斯均值 | 原始域 `pair1` 差值 | 原始域 `pair2` 差值 |
| --- | ---: | ---: | ---: | ---: |
| `tum_desk` | `139.08 → 141.21` | `150,000 → 150,000` | `+0.052 dB / −0.00293 SSIM` | `+0.186 dB / +0.00265 SSIM` |
| `pipes` | `194.42 → 214.67` | `79,447 → 137,189`（`+73%`） | `+1.618 dB / +0.01670 SSIM` | `−2.373 dB / −0.01396 SSIM` |
| `office` | `195.67 → 209.20` | `76,938 → 115,993`（`+51%`） | `−0.265 dB / +0.00365 SSIM` | `−0.284 dB / +0.00175 SSIM` |

## 结论与取舍

尽管 `ignore_two_view_tracks=False` 在 TUM 轨迹精度与 512px 快速档上带来更多几何锚点并改善桌腿/箱壁边缘，但在默认产品档 **`1024px / 6,000 步`** 下，未经过三视角约束的二视角锚点明显放大最终高斯数量（`pipes +73%`、`office +51%`）、拖慢训练 `13.5–20.3 s`，并导致 `office` 两对 PSNR 均退化（`−0.265 / −0.284 dB`）且 `pipes` 均值从 `17.926` 降至 `17.549 dB`。因此**不采用**，保持 COLMAP 默认 `ignore_two_view_tracks=True`。
