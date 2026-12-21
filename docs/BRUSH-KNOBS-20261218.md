# 第 18 轮：Brush v0.3.0 未测训练/增点超参多臂筛查（未采用）

- 日期：2026-12-18
- 对比基线：固定使用第 12 轮（`b08b7ee`）三场景候选 SfM（`.data/benchmarks/ba-tol5e5-polish-20261216/jobs/{pipes,office,tum_desk}-1-candidate`），512 长边 / 3,000 步 `brush_app_fused`（`--seed 42 --max-splats 150000 --refine-every 100 --growth-select-fraction 0.1 --growth-stop-iter 2400 --ssim-weight 0.2 --lr-mean 2e-5`）。
- 候选调整：
  - `ssim_025` / `ssim_015`：分别将 `--ssim-weight` 调整为 `0.25` 与 `0.15`。
  - `refine50_005`：将 `--refine-every` 缩短为 `50` 且 `--growth-select-fraction` 同步减半为 `0.05`（保持每百步名义扩张比例，加倍修剪浮游高斯频率）。
  - `lr_mean_1e5`：将初始位置学习率 `--lr-mean` 从 `2e-5` 降至 `1e-5`。
- 参考：[Brush v0.3.0 config.rs](https://github.com/ArthurBrussee/brush/blob/v0.3.0/crates/brush-train/src/config.rs)。
- 原始实验目录：`.data/benchmarks/round18-brush-screen-20261218/summary.json`。

## 实测结果（统一 512px 网格 `scripts/compare_quality.py --size 512 --error-grid 4`）

| 场景 | 方案 | 耗时 (s) | 高斯数 | 对比基线 PSNR / SSIM | ΔPSNR (dB) | ΔSSIM |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `pipes` | `baseline` | `9.82` | `11,812` | `17.680 / 0.72640` | — | — |
| `pipes` | `ssim_025` | `9.79` | `12,204` | `17.638 / 0.73725` | `−0.042` | `+0.01086` |
| `pipes` | `ssim_015` | `9.68` | `10,844` | `17.270 / 0.72947` | `−0.410` | `+0.00308` |
| `pipes` | `refine50_005` | `10.66` | `14,413` | `17.657 / 0.72889` | `−0.023` | `+0.00250` |
| `pipes` | `lr_mean_1e5` | `9.73` | `11,505` | `18.635 / 0.73179` | `+0.955` | `+0.00539` |
| `office` | `baseline` | `10.70` | `14,602` | `20.735 / 0.86463` | — | — |
| `office` | `ssim_025` | `10.67` | `15,345` | `21.302 / 0.86864` | `+0.567` | `+0.00401` |
| `office` | `ssim_015` | `10.42` | `14,073` | `20.523 / 0.85689` | `−0.212` | `−0.00774` |
| `office` | `refine50_005` | `11.81` | `17,779` | `21.132 / 0.86298` | `+0.396` | `−0.00165` |
| `office` | `lr_mean_1e5` | `10.66` | `14,455` | `20.622 / 0.86248` | `−0.113` | `−0.00216` |
| `tum_desk` | `baseline` | `24.44` | `72,096` | `23.005 / 0.83613` | — | — |
| `tum_desk` | `ssim_025` | `24.95` | `76,983` | `22.921 / 0.83905` | `−0.084` | `+0.00292` |
| `tum_desk` | `ssim_015` | `23.72` | `65,911` | `22.916 / 0.83264` | `−0.089` | `−0.00349` |
| `tum_desk` | `refine50_005` | `29.13` | `97,757` | `22.870 / 0.83611` | `−0.135` | `−0.00002` |
| `tum_desk` | `lr_mean_1e5` | `24.52` | `71,514` | `22.933 / 0.83565` | `−0.072` | `−0.00048` |

![512px ssim_025 同机位对照：参考图 | baseline (0.20) | ssim_025](screenshots/round18-ssim025.jpg)

## 结论与取舍

1. `--ssim-weight 0.15`、`--refine-every 50 --growth-select-fraction 0.05` 与 `--lr-mean 1e-5` 在多场景均出现留出质量回落，且 `refine50_005` 额外膨胀 `22%–36%` 高斯点并拖慢 `tum_desk`（`24.44 → 29.13 s`），明确不采用。
2. `--ssim-weight 0.25` 虽在三场景提高 SSIM（`+0.00292` 至 `+0.01086`），但伴随点数增加 `3.3%–6.8%`（`tum_desk` 增加 `4,887` 个高斯、`+0.51 s`），`pipes` 与 `tum_desk` PSNR 微降，且同视角渲染图显示 `office` 前景边缘薄雾并未根除；按“不以增点或指标互换作为优化收益”准入原则，不予采用。
3. 另行核对 COLMAP 3.13.0 CPU 精确暴力描述子匹配 `cpu_brute_force_matcher=True`：相比默认 FLANN 近似匹配，`pipes` 匹配耗时由 `1.295 → 9.757 s`、`office` 由 `0.762 → 5.346 s`、`tum_desk` 单块即超 `34 s`（FLANN 全量 `13.125 s`），速度慢约 `7×–10×`，维持默认 FLANN。
