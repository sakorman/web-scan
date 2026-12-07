# M5 上融合 Brush 的 RGB 训练损失

Brush v0.3.0 的融合路径用 WGSL 计算 RGB L1 与逐通道 SSIM。第一遍按 16×16 图块计算 11×11 窗口统计量、局部导数和各块损失，第二遍把解析梯度写到图像张量，Burn 汇总图块损失并将上游梯度传回光栅器。数学目标沿用 Brush 的权重、零填充及均值归一化。含透明度或掩码的批次沿用原路径。实现参考 Watanabe 与 Konno 的公式，依赖为 Rust、Burn、WGPU 和 Metal。[SprintGS 附录 D.4](https://arxiv.org/html/2611.33796v1) · [上游源码及 Apache-2.0 许可](https://github.com/ArthurBrussee/brush/tree/3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486) · [补丁](benchmarks/brush-fused-loss.patch)

## 实拍对照

2026-12-07 在 Apple M5 上从同一份 SfM 稀疏点开始训练。pipes、office、desk 分别定位 14/14、26/26、97/97 张，失败视角均为零，训练和留出分别为 12/2、22/4、84/13 张。ETH3D 两组用共享 RADIAL 内参求姿、去畸变后训练，TUM desk 使用 RGB 自研位姿和固定针孔内参。留出照片参与过上游求姿。相机、输入、评分照片、分辨率均在场景内固定。ETH3D 留出评分为 512×341，desk 为 512×384。[相机与数据](TUM-DENSE-RGB.md)

同一二进制切换环境变量，每组 3,000 步，完整 SH3，长边 512，高斯上限 50,000，每 100 步细化，第 2,400 步结束增长，每 500 步导出，每 1,000 步原生留出评分。每条路径先预热 10 步，再以种子 42 和 43 交换基线与候选的先后顺序。GPU 串行，浏览器在全部训练结束后打开。下表为两次均值，秒数从 Brush 启动计至退出，含读取、训练、评估和导出；使用已准备的相机，不含 SfM。

| 场景 | 原版 → 融合（秒） | 加速比 | PSNR（dB） | SSIM |
| --- | ---: | ---: | ---: | ---: |
| ETH3D pipes | 23.37 → 10.34 | 2.26× | 18.847 → 18.935 | 0.78466 → 0.78486 |
| ETH3D office | 24.75 → 11.40 | 2.17× | 21.876 → 21.750 | 0.89271 → 0.89053 |
| TUM desk | 36.20 → 21.45 | 1.69× | 23.952 → 23.968 | 0.83543 → 0.83426 |

六个配对均加快。事先约定各场景两次平均的下降不超过 0.2 dB 和 0.005 SSIM，三组均通过。单次仍有起伏，种子 43 的 pipes 下降 0.773 dB，office 下降 0.434 dB。逐次实际高斯、PLY 字节、同机位照片及各阶段评分见数据。四组 GPU 数值用例涵盖 1×1、奇数尺寸、平坦图和高对比边缘，损失最大绝对差 2.31×10⁻⁷，乘以上游梯度后逐像素最大误差 7.16×10⁻⁷。局部导数暂存每个 RGB 像素 48 字节，未测整个进程的峰值内存。[逐次结果](benchmarks/brush-fused-loss.json)

另从本机 8787 的标准任务接口新建 pipes 项目重建，14 张全部定位，重新执行 SfM 用时 6.11 秒，训练与模型导出阶段 12.55 秒，任务内共 18.73 秒，客户端从提交到下载校验共 19.25 秒。得到 11,701 个高斯，留出 20.082 dB / 0.79566，下载的 PLY 包含完整 SH3。该次单独测试没有端到端基线。

种子 42 的留出图每行依次为原片、原版、融合。pipes 的管边和地面仍有拖影，office 的白板边缘较淡，desk 的键帽及书封小字仍模糊。六个模型从相同拍摄视角向右转动 45 像素、向上 6 像素，转向后 pipes 管件附近仍有重影。目视范围仅限图示机位与短距离运动。

![留出原片、原版和融合结果](screenshots/fused-loss-camera.jpg)

![相同拖动距离下原版和融合结果](screenshots/fused-loss-turn.jpg)

## 构建与使用

在已有官方 Brush 的 Web Scan 根目录执行下列命令。使用独立的上游源码目录与 Rust release 配置。

```sh
git clone --branch v0.3.0 https://github.com/ArthurBrussee/brush.git .tools/brush-fused-src
git -C .tools/brush-fused-src apply "$PWD/docs/benchmarks/brush-fused-loss.patch"
cargo test --locked --release --manifest-path .tools/brush-fused-src/Cargo.toml -p brush-train --lib fused_matches_values_and_pixel_gradients
cargo build --locked --release --manifest-path .tools/brush-fused-src/Cargo.toml -p brush-app --bin brush_app
install -m 755 .tools/brush-fused-src/target/release/brush_app .tools/brush/brush_app_fused
```

Apple Silicon Mac 上，已有官方引擎且安装了上述同目录可执行文件时，Web Scan 的 512 长边任务自动选择融合版。设置 `WEBSCAN_FUSED_LOSS=0` 后启动服务可使用原路径；显式指定 `WEBSCAN_BRUSH` 时优先使用该引擎。直接运行带补丁的 Brush 时，设置 `WEBSCAN_FUSED_LOSS=1` 可启用融合计算。1024 精细档的两组 ETH3D 场景在长训练中超出留出画质容差。[1024 档与峰值内存](BRUSH-FUSED-1024.md) · [数据集作者与许可](../THIRD_PARTY_NOTICES.md)
