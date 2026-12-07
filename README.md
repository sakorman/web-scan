# Web Scan

Web Scan 是一个在本地运行的三维重建工具。导入同一处空间的多视角照片，在浏览器里查看、漫游，并下载生成的 3D 高斯模型。

无需注册账号，照片和模型保存在自己的电脑上。工作台左侧切换项目，中间查看模型，右侧调整重建参数。主要开发环境是 Apple Silicon Mac，相机求解使用 COLMAP，GPU 训练使用 Brush，另有用于调试的 CPU 训练路径。

每轮改动、验证结果和未采用的实验见 [Changelog](CHANGELOG.md)。

## 采集详情

采集页参考 Aholo Reality 的操作顺序：顶部显示项目名、照片数量和还差多少张，接着是相机采集与照片 / 视频导入，最后点“完成并重建”。普通采集至少需要 12 张不同照片；校准示例保留较低门槛。

![采集详情页](docs/screenshots/07-capture.png)

导入照片时会保留有效的 EXIF 等效焦距，供相机求解使用；没有这项信息时仍按原流程估计。服务端允许不超过 4800 万像素的原图，并统一缩到 2400 像素长边；项目会记录源图和规范化尺寸，压缩文件仍限制为 16 MB。[焦距先验验证](docs/FOCAL-PRIOR.md) · [高像素照片边界与实测](docs/HIGHRES-INGEST.md)

视频在浏览器里抽成 JPEG 后上传，支持浏览器能解码的 MP4、MOV、WebM；单段不超过 250 MB、5 分钟，最多抽取 120 帧，也会遵守每项目 200 张的限制。原始视频不会传到后端。

详情页链接带 `?p=项目ID`，刷新后可以回到同一项目。“删除项目”会先确认，只从列表隐藏，保留本地文件；可通过 `POST /api/sessions/{id}/restore` 恢复。

## 一屏工作台

重建完成后，模型、照片缩略条、重建参数和任务状态放在同一屏里，主页面不用上下翻。照片全集、单张大图、日志、下载选项和帮助各自打开面板。项目首页每页显示 6 个项目，手机上点“重建”展开设置。

## 重建示例

没有现成的照片，可以点 **示例项目**。目前提供 [ETH3D](https://www.eth3d.net/datasets) 办公室 26 张、管道房 14 张，以及 [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) 连续桌面 96 帧。每组都是同一空间的多视角实拍，导入后计算相机位姿、训练高斯，再下载模型。TUM 示例只使用彩色照片，原生分辨率为 640×480。另有可用配准深度的[离线求姿与训练对照](docs/RGBD-ODOMETRY.md)。

![办公室、管道房和连续桌面三组实拍示例](docs/screenshots/35-three-photo-samples.jpg)

下面是 ETH3D 的一间办公室。26 张照片，COLMAP 全部定位成功；在本机训练 6,000 步后，生成了 50,223 个高斯。截图来自实际运行的页面，可以看到桌椅、显示器和窗户，也能拖动视角走到旁边看看。

![办公室重建结果，右侧为训练设置与完成状态](docs/screenshots/03-room.png)

这次总任务耗时 73.47 秒，其中不包括下载和上传照片的时间。它是这组数据在这台电脑上的一次结果，换个房间、换台机器，耗时和画质都会变。墙面和细节仍有模糊，离专业扫描工具还有距离。

截图来自本地运行页面，模型由 [ETH3D office](https://www.eth3d.net/datasets) 的实拍照片重建。

### 导入照片

先给采集起个名字，再选择照片或视频。上传完成的图片会显示在底部缩略条，点“全部照片”打开照片墙；拍的是同一处空间，相邻视角要有足够的重叠。

![独立照片面板中的26张办公室照片](docs/screenshots/02-photos.png)

本地有两种常用模式：

| 模式 | 什么时候用 |
| --- | --- |
| 本地 GPU · 室内质量 | Mac 上的主要使用方式。调用 Brush，用动态增点和 SH3 训练室内场景。 |
| 本地 CPU · 参考实现 | 检查安装和算法流程。分辨率低、点数少，能跑，但画面比较粗。 |

训练时可以看到当前阶段，也能打开日志或取消任务。返回项目列表不会停止计算，列表会继续更新状态。

![一屏内显示的重建任务与取消入口](docs/screenshots/04-training.png)

有序、固定镜头的照片也可通过离线实验估计位姿。Apple Metal 运行稀疏光流，CPU 负责几何估计。三组实拍的覆盖均低于默认 COLMAP 流程。[命令与逐场景结果](docs/ORDERED-RGB-POSE.md)

### 导入已有相机位姿

如果已有去畸变的照片、相机和稀疏点，可直接导入本地工作台。运行后刷新历史列表，打开新采集即可训练和下载模型。非默认数据目录通过 `--data` 指定。[支持格式和实拍验证](docs/POSED-IMPORT.md)

```sh
.venv/bin/python -m webscan.import_poses /path/to/undistorted --name "已定位的房间"
```

ARKitScenes 的彩照、逐帧内参、轨迹与配准深度可先转换为这一格式。[设备实拍示例与准备命令](docs/ARKITSCENES.md)

### 日常查看和手机页面

左边可以随时切换项目，项目首页分页显示之前的采集、照片数量和重建状态。失败的任务也会留下，方便回头查原因。

![本地项目工作台](docs/screenshots/01-workspace.png)

手机上把主要空间留给模型，重建设置从右上角展开。可以切换环绕和漫游，直接拖动画面调整视角。下面是浏览器缩到 390 像素宽时的截图；真实手机的相机授权、HTTPS 和后台切换还需要继续实机测试。

<img src="docs/screenshots/05-mobile.png" width="390" alt="390像素宽的办公室漫游页面">

训练期间会显示实际步数与当前高斯数。训练器退出后直接进入模型校验，减少等待下一次进度检查的延迟；[实测范围](docs/COMPLETION-WAIT.md)。最终模型校验通过后，自动清理这次任务的中间 PLY，保留最终 PLY 和 splat 下载。实验记录见 [持续迭代记录](docs/ITERATIONS.md)。

网页预览的中间缓冲使用更高精度，固定模型的六个测试视角均有小幅评分改善；会增加一些 GPU 缓冲占用。[预览对照与代价](docs/VIEWER-PRECISION.md)

模型静止后停止重复绘制，拖动、缩放或切换视角时再更新。查看原照片或切到后台时暂停模型绘制，减少无效开销。[查看器测试记录](docs/VIEWER-PERFORMANCE.md)

## 检查画质

模型支持 **拍摄视角**：按相机内参、位置和方向还原画面，点击“对照原照片”可在模型与去畸变照片之间切换。模型和原照片使用相同画幅。老任务没有照片尺寸信息时仍可漫游，重新重建后才有精确对照。

“历史结果”可以查看之前的模型，链接也会保存选中的任务。右侧的“下次重建”参数与正在查看的历史结果分别保存；点“质量报告”查看当前结果的实际配置、定位数量、未定位照片、稀疏轨迹相对偏低的视角、相对偏高的重投影残差、相对孤立的拍摄位置、位置重合导致的原地旋转、相机朝向，以及相对其它照片明显缺少图像细节的视角。若同一照片同时命中稀疏支撑和图像细节提示，会排在“优先复查视角”里，方便先对照原图判断是否补拍；不会自动删除照片或修改训练。大面积纯色、失焦、抖动、过曝和重压缩都可能造成低分，所有提示都用于复查或补拍相邻、侧向、反向或横移视角，不是模型质量分数。[稀疏轨迹规则](docs/SPARSE-COVERAGE.md) · [相对重投影复查](docs/REPROJECTION-REVIEW.md) · [拍摄位置间隔](docs/POSE-SPACING.md) · [原地旋转提示](docs/PARALLAX.md) · [拍摄朝向](docs/POSE-DIRECTION.md) · [图像细节实测](docs/IMAGE-DETAIL.md) · [优先复查实测](docs/CAPTURE-REVIEW.md)

评测与最终模型分开：最终模型默认使用全部定位照片；做算法对照时，在更多设置里选择“留出部分照片”。后者每 8 张留出 1 张，但这些照片仍参与过上游位姿计算，指标不是完全独立的端到端评测。没有留出评估时，项目列表的照片封面会明确标为“采集封面”。

留出评测任务会检查最终步数、图片集合、尺寸和指标；缺图或评测失败时明确报错，保留训练器输出供排查。重复算法对照还会锁定每张留出参考图的文件名、摘要和画幅，数量相同但不是同一组照片也不会汇总。[评测校验说明](docs/EVALUATION.md) · [对照身份检查](docs/BENCHMARK-IDENTITY.md)

若相机模型本身不同，去畸变参考图也不同，不能直接运行普通对照。`scripts/compare_raw_quality.py` 会校验两次任务的原始照片摘要，再按各自 COLMAP 相机反畸变关系把渲染图投回同一原始像素网格；PSNR / SSIM 只在两次投影都有效的交集内评分，并可写出同视角的原始域图片供人工复查。留出照片仍参与上游 SfM，因此这也不是独立端到端评测。[同镜头实测与命令](docs/SHARED-RADIAL.md)

对照结果与适用范围见 [画质优化实测](docs/QUALITY.md)。

DSP-SIFT 两次对照改善 pipes，但 office 的 SSIM 两次回退，因此仍保留现有默认特征提取；不把更多稀疏点直接视为质量提升。[配置、原始域评分与截图](docs/DSP-SIFT.md)

`scripts/benchmark_holdout_support.py` 可离线检查高误差区域有多少稀疏轨迹被训练照片共同看到，列出来源照片并排除留出观测。零轨迹不等于没有拍到，有轨迹也不保证完整表面覆盖。[方法与局限](docs/HOLDOUT-SUPPORT.md)

同配置重复重建可用 `scripts/compare_repeats.py --jobs ID1 ID2 ID3 --output 结果.json` 汇总均值、样本标准差与极差，并查看逐视角波动。需通过项目虚拟环境运行、设置 `PYTHONPATH=.`；工具会拒绝输入、相机、引擎、种子或配置不一致的任务。[完整命令与实拍结果](docs/REPEATABILITY.md)

同一相机下比较两份模型时，可给 `scripts/compare_quality.py` 加 `--error-grid 4`，查看每张留出照片 16 个区域的 RGB 均方误差、有符号平均色偏及中心化误差，定位需要放大复查的位置。分解不校色，也不把剩余项当成几何误差。[分区示例](docs/HOLDOUT-GRID.md) · [色偏实测](docs/PHOTOMETRIC-BIAS.md)

查看墙面等弱纹理区域时，可将留出视角的轨迹审计 JSON 与对应去畸变照片传给 `scripts/benchmark_texture_support.py`，得到每格纹理强度和跨照片轨迹数。[命令与实拍示例](docs/TEXTURE-SUPPORT.md)

要检查缺少轨迹的区域是否更容易渲染出错，可用 `python -m scripts.benchmark_support_error` 对同相机、同照片的两份留出重建比较分区误差。[命令与实拍对照](docs/SUPPORT-ERROR.md)

同一场景有多次默认重建时，`python -m scripts.benchmark_pixel_recurrence` 可从历史留出渲染生成高误差像素掩码，并统计这些位置在另一份模型中占多少误差。[实拍示例与命令](docs/PIXEL-RECURRENCE.md)

训练照片的对应颜色可用 `scripts/benchmark_track_color.py --job ID --output 结果.json` 离线核验，先通过项目虚拟环境运行并设置 `PYTHONPATH=.`。工具排除留出颜色、同一轨迹中有重复关联的照片组及大重投影误差，保留其他照片的独立观测；结果不代表曝光或几何真值。`--duplicate-policy reject-track` 可复现旧版整轨迹排除。[当前方法与实测](docs/TRACK-OBSERVATIONS.md) 重复照片关联已追溯到原始 SfM；整条删去初始化点未改善双场景质量，默认不采用。[筛选实验与复现](docs/TRACK-FILTER.md)

离线共同网格评分会复用同一参考照片的局部统计；四组固定模型实测耗时减少约 15%–21%，验证照片的新旧 PSNR / SSIM 完全一致。这只加快评分，不改变重建质量。[范围与复现](docs/REFERENCE-METRICS.md)

新任务会保存原始内参与照片身份清单，复用 SfM 缓存的任务也可进行原始域评测；原图被改动或丢失时拒绝评分。历史缓存任务若缺少原始内参，需要重新重建。[验证与兼容范围](docs/RAW-CACHE-EVALUATION.md)

近期的 200 步增点间隔筛查会少生成约三分之二的高斯，但两组室内照片的留出评分均下降，默认仍为 100 步。[对照、同视角图片与限制](docs/REFINEMENT-200.md)

已有留出结果可以离线补充LPIPS感知评分，与PSNR / SSIM一起查看；脚本会校验相机和照片，评分尺寸不超过双方原生渲染，并记录实际宽高。[使用方法与实测](docs/PERCEPTUAL-EVAL.md)

![全照片训练的管道房模型与拍摄视角对照](docs/screenshots/14-final-pipes.jpg)

## 下载重建模型

重建完成后，点模型上方的 **下载模型**，桌面右侧也有同一个入口。手机无需展开设置，直接从画面上方下载。

- **PLY**：推荐，保存完整训练输出的高斯参数和颜色系数。
- **splat**：适合网页查看，只保留基础颜色。
- 相机参数和训练报告也可以单独保存。

Brush 模型发布前会检查非空模型、完整 SH3 字段和有效颜色系数，异常输出会保留供排查。[模型校验与回归](docs/PLY-VALIDATION.md)

数值检查按连续小块扫描，避免逐字段反复读取模型；两组大模型的独立转换实测各少约 25–45 毫秒，校验规则和输出内容不变。[测量与限制](docs/PLY-VALIDATION-SCAN.md)

导出时直接写入模型数组，减少整份文件的临时内存复制。两个大模型的转换进程峰值内存下降约 34%–36%，输出文件逐字节一致；这不代表训练显存或总重建耗时的同比下降。[实测范围](docs/EXPORT-MEMORY.md)

面板会显示文件大小，下载文件名包含项目名和任务编号。文件从本机直接传输，支持 HTTP Range；不会重新训练或转换模型。

<img src="docs/screenshots/06-downloads.png" width="351" alt="手机上的3DGS模型下载面板">

## 在自己的电脑上跑

准备 Python 3.12 和 Node.js 20+。当前支持 macOS、Linux；Windows 的进程管理还没适配。

```bash
git clone https://github.com/sakorman/web-scan.git
cd web-scan

python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
npm ci
npm run build

.venv/bin/python -m webscan
```

打开 [http://127.0.0.1:8787](http://127.0.0.1:8787)。后端会一起提供网页，不必再单独启动前端。以后可以直接运行 `./start.command`。

首次运行可打开「示例项目 → 调试用校准场景」，检查训练和预览是否正常。校准场景使用已知相机位姿，普通照片则由 COLMAP 求解位姿。

照片、任务和结果都放在 `.data/`，不会提交到 Git。API 文档在 `/docs`。

项目记录的数据库连接会在事务提交或回滚后关闭，避免等到垃圾回收才释放文件资源。[连接释放实测与限制](docs/CONNECTION-LIFETIME.md)

队列按创建顺序领取重建任务。数据库正被其他请求写入时，待领任务保留到下次轮询；空队列只读取状态。[锁竞争实测](docs/QUEUE-LOCK.md)

`GET /api/health` 会检查项目记录可读性与后台队列是否运行；失败返回 503，并提供 `database_available` / `worker_running` 字段。此检查不保证所有文件或 GPU 训练可用。[故障检查与恢复验证](docs/SERVICE-READINESS.md)

### 启用 Mac GPU 训练

```bash
.venv/bin/python scripts/install_brush.py
./start.command
```

安装脚本下载 Brush 0.3.0 的官方二进制，并核对 SHA-256。重启服务后，可以选择「本地 GPU · 室内质量」。也可以通过 `WEBSCAN_BRUSH=/绝对路径/brush_app` 使用已有安装。

Apple Silicon Mac 可并列安装融合损失引擎，512 长边 RGB 训练自动使用。M5 三组实拍的训练、评估与导出平均加速 1.69–2.26 倍。1024 精细档的两组 ETH3D 留出画质超出容差，继续使用原版损失。[512 档构建与实测](docs/BRUSH-FUSED-LOSS.md) · [1024 档对照](docs/BRUSH-FUSED-1024.md)

新任务的训练报告记录所用程序的自报版本、文件 SHA-256 和种子。固定种子仍不保证两次模型完全相同，适合核对实验条件时一并查看。[训练器标识与验证](docs/ENGINE-IDENTITY.md)

新项目默认使用精细档：6,000 步、1024 像素长边、15 万高斯预算，并使用全部已定位照片训练。点重建标题旁的“更多设置”，可切换快速预览（3,000 步 / 512 像素）；已有项目保留之前的参数。高斯上限是预算，实际生成数量可能小得多。精细档通常需要数分钟。

同一镜头且全程未变焦的照片，可以在“更多设置 → 照片来自”中选择同镜头模式；混合相机、变焦或不确定时保持默认。默认模式使用保守的 `SIMPLE_RADIAL` 内参；同镜头模式使用 `RADIAL`，让固定镜头估计第二个径向畸变系数。默认模式仅在照片尺寸完全一致、已知的 35mm 等效焦距不冲突且定位不足时，才尝试一次同镜头路径，并且只有定位覆盖和稀疏几何同时改善、重投影误差仍在门槛内才采用。同镜头重试复用这一批照片的 SIFT 特征，并以新内参重新匹配和验证几何。[重试耗时](docs/RETRY-FEATURES.md) 缺少焦距提示不会阻断原有流程。结果会写进质量报告；这不是对混合镜头的自动合并，也不保证画质提升。[定位回退实测](docs/CAMERA-FALLBACK.md) · [同镜头 RADIAL 验证](docs/SHARED-RADIAL.md)

### 准备公开数据集照片

下载一次即可。三组照片独立准备，先选一组就能开始：

| 示例 | 实拍照片 | 官方归档大小 | 本地位置 |
| --- | --- | --- | --- |
| ETH3D office · 办公室 | 26 张 | 约 220 MiB | `.samples/eth3d-office/` |
| ETH3D pipes · 管道房 | 14 张 | 约 105 MiB | `.samples/eth3d-pipes/` |
| TUM freiburg1_desk · 连续桌面 | 96 帧 | 约 328 MiB | `.samples/tum-freiburg1_desk/` |

办公室：

```bash
curl -L --fail --continue-at - \
  https://www.eth3d.net/data/office_dslr_jpg.7z \
  -o /tmp/office_dslr_jpg.7z

.venv/bin/python scripts/prepare_indoor.py /tmp/office_dslr_jpg.7z
```

管道房：

```bash
curl -L --fail --continue-at - \
  https://www.eth3d.net/data/pipes_dslr_jpg.7z \
  -o /tmp/pipes_dslr_jpg.7z

.venv/bin/python scripts/prepare_indoor.py /tmp/pipes_dslr_jpg.7z --scene pipes
```

准备脚本单次读取归档，本机 pipes / office 分别约 5.5 / 11.2 秒，输出照片与旧版逐字节相同。[准备速度与重建回归](docs/SAMPLE-PREPARATION.md)

准备脚本需要支持 7z 的 libarchive `tar`，macOS 自带。它会把照片缩到长边 1600 像素，保存原文件名、来源和 SHA-256 清单。准备好后重新打开「示例项目」，点「导入这组照片」；不用重启后端。照片不完整时按钮不会启用，导入前还会校验文件有没有改变。

连续桌面：

```bash
curl -L --fail --continue-at - \
  https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz \
  -o /tmp/rgbd_dataset_freiburg1_desk.tgz
.venv/bin/python scripts/prepare_tum.py /tmp/rgbd_dataset_freiburg1_desk.tgz
```

按时间戳顺序均匀选择 96 帧 RGB，保持 640×480 原始尺寸。这组照片来自同一镜头，可在更多设置中选择“同镜头”。归档里的深度、真值位姿和原始标定不参与重建。[来源、采样和实测](docs/TUM-DESK.md)

重建只使用照片，不读取数据集自带的相机标定或模型。程序生成的校准图保留在面板底部的调试选项中。

ETH3D 照片来源：Schöps 等人的 ETH3D / CVPR 2017 数据集，采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)（署名、非商业、相同方式共享）。照片及其衍生模型不在本项目 MIT 许可证的范围内；README 中含这些照片或重建结果的截图同样保留数据集许可。原图和模型不提交到 Git，下载的训练报告会记录来源与许可。

TUM 照片来源：Sturm 等人的 TUM RGB-D Benchmark / IROS 2012，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。示例面板、来源清单和训练报告分别保留两种数据集的作者与许可。

### 用手机拍

手机和电脑连到同一个网络后，需要一个手机信任的 HTTPS 地址。普通的 `http://电脑IP:8787` 通常无法调用摄像头。

```bash
WEBSCAN_ALLOWED_HOSTS=192.168.1.10 \
  .venv/bin/python -m webscan --host 0.0.0.0 \
  --cert /path/to/trusted-cert.pem --key /path/to/private-key.pem
```

把 IP 和证书路径换成自己的，手机访问 `https://实际地址:8787`。证书要覆盖这个地址。页面进入后台会暂停拍摄，已经缓存的照片可以回来后继续上传。

目前没有多用户登录和权限隔离，适合本机或受信任的局域网使用，不要直接放到公网。

## 导入和重复重建提速

图片 / 视频现在最多 3 路并发上传，视频抽帧不用等每张照片传完。服务端会恢复原始帧顺序，上传断开后仍可以从照片面板恢复。

同一组照片调整步数重新训练时，会复用校验通过的相机和去畸变结果。一次本地办公室对照测试中，1000 步任务从 16.76 秒降到 7.12 秒，其中 SfM 从 8.60 秒降到 0.034 秒。这是同一采集重复训练的收益，首次重建仍需要完整求位姿。

具体条件、缓存规则和复现命令见 [性能记录](docs/PERFORMANCE.md)。

兼容 splat 下载采用分块转换；两份实拍大模型的转换峰值内存降低约 20%–22%，完整 SH3 PLY 与 splat 文件内容不变。[测量范围与复现](docs/SPLAT-CHUNKS.md)

位姿流程先按采集顺序登记照片，再并行提取特征，避免完成先后改变图像编号。两视图几何验证使用固定种子并写入报告，后续相机求解和训练仍可能波动。连续照片的顺序匹配已完成筛查，但定位覆盖和留出画质没有同时通过，因此默认仍用穷举匹配。[图像顺序](docs/SFM-ORDER.md) · [几何匹配重复性](docs/SFM-SEED.md) · [顺序匹配筛查](docs/SFM-SEQUENTIAL.md)

DSP 与仿射形状估计也完成了实拍对照，但 office 留出 SSIM 仍下降，默认保留普通 SIFT。更多特征或稀疏点不能单独证明覆盖和画质改善。[DSP 对照](docs/DSP-SIFT.md) · [仿射组合与局部支撑](docs/AFFINE-DSP.md)

可选离线脚本 `scripts/benchmark_depth_prior.py` 用独立图像区域检查相对深度与 SfM 的对齐。Depth Anything V2 Small 已在 MPS 跑通，但仅 23/34 张训练图通过本轮门槛，暂不用于补点；模型和依赖单独下载，不增加应用运行依赖。[坐标约定、许可、结果与复现](docs/DEPTH-PRIOR.md)

`scripts/benchmark_gmdepth.py` 可用训练图对与 SfM 位姿离线运行 UniMatch 深度估计，支持 CPU/MPS。固定实拍检查未优于已有单目基线，暂不接入初始化；外部源码与权重单独准备。[相机适配、实测与复现](docs/GMDEPTH.md)

`scripts/benchmark_gmdepth_cycle.py` 进一步用固定图对做正反向深度一致性筛查，输出支持、冲突和往返失败掩码。TUM 支持区域误差较低但覆盖不完整，默认重建仍不改变。[筛查规则、结果与限制](docs/GMDEPTH-CYCLE.md)

内置双向推理共用同一组近远界。13 个图对中，对齐搜索范围后，内置反向与独立反向的最大相对差低于 0.000435%；现有筛查继续按视角独立估计范围。[对照方法与复现](docs/GMDEPTH-BIDIR.md)。补齐另 9 个目标的传感器参考后，两种范围的平均误差接近。[逐目标核验](docs/GMDEPTH-TARGETS.md)

`scripts/benchmark_depth_consistency.py` 进一步检查跨视图深度、往返重投影和视差，输出支持与冲突分布。当前两场景只有约 9%–11% 候选采样位置获得两个额外视角支持，且部分仍有其他视角冲突，尚不生成补充点云。[结果与适用范围](docs/DEPTH-CONSISTENCY.md)

`scripts/benchmark_sensor_depth.py` 可用 TUM 已配准传感器深度离线核验相对预测。预选照片中 11 张匹配有效，检查区域平均相对误差为 5.66%，另有约 27% 位置缺测；测量值只用于全局尺度与评分，不进入重建或补点。[方法、数据与限制](docs/SENSOR-DEPTH.md)

`scripts/benchmark_depth_reprojection.py` 核验固定分组代表，要求来源与两个目标都有视差，并将传感器核验限制在同一组 RGB 支持照片的检查格。旧版宽松轴向支持计数不能证明新增几何可靠；更正后 TUM 1% 正 / 逆序仅 7 / 5 组通过，仍不启用补点。[核验规则、输入校验与复现](docs/DEPTH-REPROJECTION-AUDIT.md)

`scripts/benchmark_depth_support.py` 在原始 RADIAL 相机下生成纯 RGB / SfM 支持掩码，再与冻结传感器检查位置对照。当前 TUM 支持区域误差较低，但仅保留 7.37% 位置；仍作为离线诊断，不进入默认补点或训练。[结果与复现](docs/DEPTH-SUPPORT.md)。另可[核验候选与已有稀疏点的距离](docs/DEPTH-OVERLAP.md)，区分图像上的空白和可能的新三维覆盖。[空间分组与照片来源检查](docs/DEPTH-GROUPS.md)显示支持数仍不足以直接决定补点。

## 技术架构

```mermaid
flowchart LR
    A[拍摄或导入照片] --> B[校验、去重、保存]
    B --> C[COLMAP 求相机位置]
    C --> D[去畸变图像与稀疏点]
    D --> E[Brush GPU / PyTorch CPU]
    E --> F[高斯模型与训练报告]
    F --> G[网页查看、漫游、下载]
```

前端是 TypeScript，后端是 Python / FastAPI，任务和采集记录存 SQLite。每次重建开独立进程，重计算交给 COLMAP、PyTorch 或 Brush。

项目包含采集页面、上传缓存、任务管理、数据适配，以及简化的 CPU 高斯渲染和优化循环。相机求解用 [COLMAP](https://github.com/colmap/colmap)，GPU 训练用 [Brush](https://github.com/ArthurBrussee/brush)，网页查看用 [Spark](https://sparkjs.dev/) 和 [Three.js](https://threejs.org/)。依赖来源与许可证见 [第三方说明](THIRD_PARTY_NOTICES.md)。

CPU 版本只优化固定数量的高斯和 SH0 颜色，没有动态增点，主要用于调试。Brush 版本保留完整 SH3 的 PLY，网页也直接加载这份 PLY，保留随视角变化的颜色。下载选项中的 `.splat` 是兼容用的基础颜色格式。不同渲染器的排序、滤波与量化仍可能带来细微差异。

还有一个可选的 CUDA / gsplat 参考后端，通过 `.venv/bin/python -m pip install '.[cuda]'` 安装。本机没有 NVIDIA GPU，这条路径尚未实测。

模块和接口细节放在 [架构文档](docs/ARCHITECTURE.md)。[路线图](docs/ROADMAP.md) 是早期设想，其中没落地的部分不要当成现成功能。

## 测试

测试覆盖采集创建、照片与视频导入、重建、模型下载、参数保存和任务状态更新。浏览器验证包括模型漫游、原照片对照、历史结果切换和手机宽度布局。

已修复的问题：

- 恢复上传后参数丢失：按项目和计算模式保存重建设置。
- 漫游重置切换了模式：重置仅作用于当前查看模式。
- 项目列表状态滞后：列表自动跟进后台任务状态。
- 切换项目后旧请求覆盖新页面：响应更新前校验项目和任务 ID。
- 异常元数据导致读取失败：上传时拒绝 NaN、Infinity 等非有限数值。

复现步骤、截图和测试结果见 [测试记录](docs/QA.md)。

```bash
.venv/bin/python -m pytest -q
npm run test:web
npm run build
```

要分开调试前后端，保留后端的 8787 端口，再运行 `npm run dev`，打开 [http://127.0.0.1:5173](http://127.0.0.1:5173)。

## 当前限制

室内漫游目前没有碰撞检测，可以穿过墙。玻璃、反光、纯色墙面和拍摄遗漏也容易出问题，拍照片时还是要多留意。

手机实拍和 NVIDIA GPU 尚未完成实机验证；WebXR 位姿接入、人物分割、Mesh / 3D 打印导出、云端分享都还没做。纯照片重建默认只有相对尺度，不能拿来精确量尺寸。服务中断后可以重新提交任务，但还不能从训练检查点接着跑。

后续重点是实际手机采集、更多室内场景回归，以及训练输入顺序和结果稳定性。

## 开源说明

原创代码使用 [MIT](LICENSE)，依赖的来源和许可证保留在 [第三方说明](THIRD_PARTY_NOTICES.md)。
