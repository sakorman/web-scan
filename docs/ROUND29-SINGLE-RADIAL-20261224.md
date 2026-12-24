# 第 29 轮：单相机固定焦距采集默认共享 `RADIAL` 内参（已采用）

- 日期：2026-12-24
- 基线提交：[`5f53697`](https://github.com/sakorman/web-scan/commit/5f53697)。
- 依据：[COLMAP Camera Models (`SIMPLE_RADIAL` / `RADIAL` / `CameraMode.SINGLE`)](https://github.com/colmap/colmap/blob/3.13.0/doc/cameras.rst)（BSD-3-Clause）与前期同镜头能力记录 [SHARED-RADIAL.md](SHARED-RADIAL.md)、[CAMERA-FALLBACK.md](CAMERA-FALLBACK.md)。
- 原始数据：
  - 三场景 SfM 内参探针：`/tmp/r29_cam_probe`
  - `TUM desk` 三对交错 `ABBAAB`（6 次完整冷启动 SfM + `1024px / 6,000 步` `brush_app_fused`）：`.data/benchmarks/round29-tum-single-rad-abba-20261224/summary.json`
  - `ETH3D pipes` 与 `office` 三对交错 `ABBAAB`（12 次完整冷启动 SfM + `1024px / 6,000 步` `brush_app_fused`）：`.data/benchmarks/round29b-eth3d-single-rad-abba-20261224/summary.json`
  - 实时队列端到端与浏览器实测：`eth3d-pipes`（`camera_mode="auto"`, `1024px / 6,000 步` 融合引擎）`.data/benchmarks/verify-round29-live/`

## 1. 问题定位

产品默认 `camera_mode="auto"` 对所有同分辨率单相机采集（视频抽帧、浏览器实时拍照、单一 EXIF 机身/焦距照片以及单一相机实拍示例）均以 `CameraMode.AUTO` 独立分配每帧一套 `SIMPLE_RADIAL` 内参（例如 `TUM desk` 优化 96 套独立 `f / k1`，`office` 26 套、`pipes` 14 套），并在注册率高于 `90%` 时跳过共享镜头重试：
- 广角/便携镜头的二阶径向畸变仅靠单帧 `SIMPLE_RADIAL` 拟合不充分，导致边缘柱面弯曲与局部对齐模糊（`pipes` 重投影 `0.845 px`、`office` `0.883 px`）；
- 连续帧各自浮动焦距造成冗余 BA 参数块与尺度/位姿漂移（`TUM desk` 96 帧中心 RMSE `2.440 cm`）。

## 2. 三场景共 18 次交错 `ABBAAB` 实测（冷启动 SfM + `1024px / 6,000 步` `brush_app_fused`）

每场景按 `auto_sr → single_rad → single_rad → auto_sr → auto_sr → single_rad` 串行执行 6 次完整冷启动 SfM（`extract_threads=6`、`match/map=8` 线程、`ba_global_function_tolerance=5e-5` 叠加末轮精确 BA）与 `1024px / 6,000 步 / 150,000` 上限融合训练（种子 `42`），由 `scripts/compare_raw_quality.py` 投回同一原始照片像素网格并仅在共同有效区域交集内按长边 `512`（`tum_desk`）/ `1024`（`pipes`/`office`）评分：

| 场景 | 方案 | 相机数 / 定位 | 稀疏点 / 重投影误差 | SfM / Brush / 端到端均值 (s) | 高斯均值 | 原始域 3 对 ΔPSNR (dB) | 原始域 3 对 ΔSSIM |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `TUM desk` | `auto + SIMPLE_RADIAL` | `96` / `96/96` | `16,337` / `1.1034 px` | `35.09 / 93.60 / 128.69` | `150,000` | — | — |
| `TUM desk` | **`SINGLE + RADIAL`** | **`1`** / `96/96` | **`16,396`** / **`1.0984 px`** | **`32.74`** / `95.87` / **`128.62`** | `150,000` | **`+0.202 / +0.071 / +0.142`**（均值 **`+0.138`**） | **`+0.00275 / +0.00206 / +0.00281`**（均值 **`+0.00254`**） |
| `ETH3D pipes` | `auto + SIMPLE_RADIAL` | `14` / `14/14` | `1,961` / `0.8449 px` | `4.95 / 93.68 / 98.62` | `78,799` | — | — |
| `ETH3D pipes` | **`SINGLE + RADIAL`** | **`1`** / `14/14` | `1,948` / **`0.5769 px`** (`−31.7%`) | `4.96 / 95.30 / 100.25` | **`77,550`** (`−1.6%`) | **`+2.803 / +2.204 / +1.871`**（均值 **`+2.293`**） | **`+0.05207 / +0.04135 / +0.04848`**（均值 **`+0.04730`**） |
| `ETH3D office` | `auto + SIMPLE_RADIAL` | `26` / `26/26` | `2,547` / `0.8834 px` | `7.33 / 92.03 / 99.37` | `77,318` | — | — |
| `ETH3D office` | **`SINGLE + RADIAL`** | **`1`** / `26/26` | `2,522` / **`0.7015 px`** (`−20.6%`) | **`7.15 / 91.80 / 98.95`** | **`77,017`** (`−0.4%`) | **`+0.830 / +1.027 / −0.089`**（均值 **`+0.589`**） | **`+0.03050 / +0.02064 / +0.00936`**（均值 **`+0.02017`**） |

TUM `groundtruth.txt` 相似变换对齐 96 帧：
- `auto + SIMPLE_RADIAL`：中心 RMSE 均值 **`2.4397 cm`**（`2.4410 / 2.4372 / 2.4410 cm`），旋转中位 **`1.3035°`**；
- **`SINGLE + RADIAL`**：中心 RMSE 均值 **`2.0922 cm`**（`2.0840 / 2.0963 / 2.0963 cm`，**误差降低 `−14.2%`**），旋转中位 **`1.2174°`**（`−0.0861°`）。

同视角原始域对照可见：`pipes` 左上墙面文字 `STECKDOSEN + KLEINVERBRAUCHER` 与金属柜竖缝畸变显著拉直、暗影减轻（`DSC_0634` 三对提升 `+3.58` 至 `+4.77 dB`）；`office` 顶灯与白板边框不再弯折模糊；`tum_desk` 大角度回扫帧 `1305031464.827759` 窗框与桌面边缘三对均提 `+0.59` 至 `+1.76 dB`。**9/9 配对 SSIM 全正、8/9 PSNR 为正**，且 `pipes` / `office` 高斯点数反而减少 `0.4%–1.6%`。

![tum_desk auto_sr 与 single_rad 同视角对照](screenshots/round29-tum-single-rad.jpg)

![ETH3D pipes 与 office auto_sr 与 single_rad 同视角对照](screenshots/round29b-eth3d-single-rad.jpg)

## 3. 保守接入策略与变更文件

为避免把不同设备、变焦拍摄或剥离 EXIF 的混合上传图错误合并为单一内参，新增 `resolve_camera_mode()` 并在安全边界内自动把 `camera_mode="auto"` 升级为共享 `RADIAL`：

1. **前置同构门**：至少 `3` 帧、规范化尺寸全部一致、若存在 `normalization` 元数据则原图尺寸全部一致，且已知 `35mm` 等效焦距无冲突；
2. **明确单相机来源证明（四选一）**：
   - 同一上传批次的单段视频抽帧（`source == "video"`）；
   - 浏览器连续拍照流（`source == "camera"`）；
   - 显式声明 `single_camera=True` 的采集来源（`webscan/samples.py` 三组实拍示例）；
   - 普通照片导入（`source == "import"`）且**全部**照片带有完全一致的相机机身与焦距 EXIF（`webscan/image_metadata.py` `camera_exif_identity()`：`make`/`model` 与 `focal_length_35mm`/`focal_length_mm`）；
   缺少 EXIF 或来源混杂的图库仍保守保持 `CameraMode.AUTO` (`SIMPLE_RADIAL`)。
3. **光学变焦回退保护**：`estimate_scene()` 直接以 `shared` 作为主路径时，若定位失败或覆盖低于 `90%`，自动复用已提取 SIFT 特征回退 `auto`；
4. **缓存键与 UI 报告**：`webscan/worker.py` 将有效相机模式纳入 `sfm_cache.cache_key`（隔离旧缓存），并仅在实际触发重试时显示回退告警；`src/main.ts` 质量报告新增直接共享 `RADIAL` 的简洁定位说明。

## 4. 实时队列验收、局限与下一步

- 独立端口 `8791` 实时导入 `eth3d-pipes` 并提交默认 `camera_mode="auto"`、`1024px / 6,000 步` 任务：`camera_mode_effective="shared"`、`camera_model="RADIAL"`、`14/14` 全定位（重投影 `0.5819 px`、`4.639 s` SfM）、`69,709` 高斯、总耗时 `98.4 s`；无头 Chrome 验证桌面 `1280×720` 与手机 `390×844` 无溢出、质量报告显示“已识别为同尺寸单相机采集，共享 RADIAL 镜头内参完成定位（14 / 14 张）”、WebGL 画布与 `0` 运行时异常。
- 局限：若用户在单段视频中全程匀速小幅变焦却未低于 `90%` 注册门槛，单一 `RADIAL` 焦距会平均折中；普通照片若已被微信等工具清空 EXIF，仍沿用保守 `AUTO + SIMPLE_RADIAL`。
- 下一步：继续观察三场景在稀疏覆盖与白墙前景条纹上的 3DGS 表现，评估更高效率的稠密/常规采集路线。
