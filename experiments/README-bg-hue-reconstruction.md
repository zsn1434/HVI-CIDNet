# I₂ + Hue 的五组重建实验

五组都继承 [`bg_light_prior / i2_hue_residual`](README-bg-light-prior.md)，默认从零开始，单阶段全网训练。可以直接选一组，也可以串行跑五组。无需先跑 Hue Joint、制作先验文件或训练额外的模型。

| 组名 | 相对原模型的改动 | 新增参数 | 总参数 |
|---|---|---:|---:|
| `i2_hue_residual`（原入口） | I₂、Hue 残差和原粗细头 | 0 | 2,264,828 |
| `multiscale_exposure` | 在粗头之后，分三级修正亮度 I | 368,857 | 2,633,685 |
| `frequency_chroma` | 对 HV 细校正进行低、中、高频调整 | 255,066 | 2,519,894 |
| `bilateral_mapping` | 在初稿进入粗头前，加入双边网格颜色映射和局部补偿 | 434,828 | 2,699,656 |
| `progressive_decoder` | 让三个分辨率的 HVI 重建结果参与后续解码 | 474,449 | 2,739,277 |
| `exposure_chroma` | 联合训练第一组的曝光模块和第二组的色度模块 | 623,923 | 2,888,751 |

## 一次跑完五组

在仓库根目录使用原来训练 `i2_hue_residual` 的 Python 环境。先将数据路径改成本机路径。默认按表中顺序串行执行五组，每个数据集和种子独立保存。以下命令合计 **20 个训练任务**，其中 Real 为两个种子。

```bash
set -e
RUN=experiments/run_bg_hue_reconstruction.sh
OUT=./results/hue_reconstruction
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1

# 只查看生成的命令
DRY_RUN=1 bash "$RUN" train real "$REAL" "$OUT" all --lpips

# Real 两个种子，每个种子 5 组
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all --lpips

# LOLv1 和 Synthetic 各 5 组
BG_SEED=1140625143 bash "$RUN" train v1 "$V1" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all --lpips
```

只跑单组时把 `all` 换成表中组名。以下示例与上面整批训练二选一。若切换了初始化或实验配方，请更换 OUT，已有运行目录不会被覆盖。

```bash
export BG_SEED=1140625143
bash experiments/run_bg_hue_reconstruction.sh train real /data/LOLv2/Real_captured \
  ./results/hue_single exposure_chroma --lpips
```

**验证集设置很重要。** 启动器优先读取 `BG_VAL`，否则使用数据根目录的 `Val`。没有验证集时仍会训练和保存 `latest.pt`，但不会逐轮评测或生成 `best.pt`。如需验证曲线，请从训练集留出独立验证集，同时把这些样本从训练目录移除。Real 中对应同一正常光图的多张低光输入应一起划分。复用测试集选轮会使最终指标偏乐观。

## 数据、损失与评测

- 每个数据根目录下准备 `Train`、可选的 `Val` 和 `Test`，各划分内使用成对的 `Low/Normal` 或 `low/high`。LOLv1 也识别 `our485` 和 `eval15`。匹配逻辑见 [runner.Pairs](runner.py)。整图补到 8 的倍数，评测时裁回原图。
- 可以单独指定 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 和 `BG_PYTHON`。默认种子为 1140625143。要并行跑不同组，可为每条单组命令配置不同的 `CUDA_VISIBLE_DEVICES`。
- 五组沿用 Adam，初始学习率 0.0001，余弦退火到 1e-7，梯度范数裁剪 0.01。原 RGB/HVI 双域重建损失、参考 HVI 坐标和 Hue 相对明暗辅助监督都保留。Hue 辅助权重默认 0.01，可用 `--prior-weight` 调整。没有额外的多尺度标签或新损失。
- Real 在 RGB 和 HVI 两个域使用权重 0.01 的 VGG19 感知损失。LOLv1 和 Syn 还使用 L1、SSIM 和边缘损失，权重分别为 1、0.5、50。首次训练需准备 VGG19 权重。`--lpips` 只用于评测，需安装 lpips 并准备 AlexNet 权重。
- 训练脚本允许追加 `--workers`、`--epochs`、`--lr`、`--eval-every` 等参数。调整裁剪尺寸会改变模型看到的上下文。做同预算对比时应保持各组一致。

| 数据集 | 轮数 | 裁剪 | batch | 验证间隔 | 评测协议 |
|---|---:|---|---:|---:|---|
| `real` | 1500 | 整图 | 1 | 1 | `lolv2-real`，RGB 输出乘 0.8 |
| `v1` 或 `lolv1` | 1500 | 256×256 | 8 | 10 | `lolv1`，饱和度门和 GT-mean |
| `syn` | 500 | 整图 | 1 | 10 | `plain` |

GT-mean 在评测时用参考图匹配平均灰度，报告 LOLv1 时请注明。推理网络本身只接收单张低光 RGB。

## 用已有 I₂ + Hue 权重初始化

可以选择 `--init-i2-hue` 加载同数据集的 `bg_light_prior / i2_hue_residual` 完整训练器 checkpoint 或仓库里的精简版。脚本核对组名和基线张量。初始化只导入模型，优化器和学习率从头开始，主干也参与训练。默认训练不需要这些文件。

```bash
RUN=experiments/run_bg_hue_reconstruction.sh
OUT=./results/hue_reconstruction_warm
REAL_PT=weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt
SYN_PT=weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt

BG_SEED=2009891128 bash "$RUN" train real /data/LOLv2/Real_captured "$OUT" all \
  --init-i2-hue "$REAL_PT" --lpips
BG_SEED=1140625143 bash "$RUN" train syn /data/LOLv2/Synthetic "$OUT" all \
  --init-i2-hue "$SYN_PT" --lpips
```

五组新增路径的输出层均从零开始。加载同一份基线权重时，首次输出与对应的原模型一致。仓库里的两份权重曾在测试集上选轮，适合预实验。正式比较建议统一从零训练或使用独立验证集选出的起点。原始 CIDNet 的裸 state_dict 使用 `--init`，两种初始化方式互斥。

## 续训和评测

运行目录为 `OUT/<real|v1|syn>/seed_<种子>/bg_hue_reconstruction/<组名>/`。每组有 `config.json`、`metrics.jsonl` 和 `latest.pt`。验证 PSNR 创新高时保存 `best.pt`。评测优先使用 `best.pt`，没有时使用 `latest.pt`。

```bash
RUN=experiments/run_bg_hue_reconstruction.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/hue_reconstruction
export BG_SEED=1140625143

# 中途断开后继续整批训练，再评测五组
bash "$RUN" resume real "$DATA" "$OUT" all --lpips
bash "$RUN" eval real "$DATA" "$OUT" all --lpips

# 仅评测一组
bash "$RUN" eval real "$DATA" "$OUT" frequency_chroma --lpips
```

单组 `resume` 读取本组 `latest.pt`，去掉初始化选项。保持种子、数据路径、总轮数、学习率、裁剪、损失等设置不变。整批 `resume ... all` 会继续已启动的组，已到总轮数的组不再训练。**还没启动的组默认从零开始**，若整批原来使用热启动，继续整批时也要传入同一 `--init-i2-hue PATH`，它仅对新启动的组生效。若在第一轮结束前中断，目录中尚无 latest.pt，请检查该目录并为这一组另选空输出目录。

## 五组具体改了什么

共同部分见 [训练入口](bg_hue_reconstruction.py)。三通道二阶亮度 I₂、匹配的 HV 半径和逆变换、Hue 特征对 I 首层的残差补偿、原始 HVI 到两个校正头的直连全部保留。解码特征依次取 1/8 的双分支瓶颈输出、1/4 的解码特征和 1/2 的 LCA6 输出。保留 `I_LCA5` 旁路。所有实验都使用原始粗头和 HV 细头。

### 1. multiscale_exposure · 多尺度曝光

[曝光模块](hue_pyramid.py) 读取各尺度的 I、HV 特征，以及下采样的低光 I₂ 和原粗校正 I。1/8 分支预测可改变整图均值的校正。1/4 和 1/2 分支再读取前一级调整后的亮度，分别补充区域和局部变化。

三层增量经过 tanh，缩放系数为 0.25、0.12、0.06。后两层分别减去本图的空间均值，再逐级上采样相加。最终增量只加到粗 I，更新后的粗结果再交给原细头。均值约束只针对后两级新增的内部亮度增量，覆盖训练裁剪或补齐后的整图。RGB 逆变换和限幅后不保证亮度守恒。

### 2. frequency_chroma · 分频色度

[分频模块](hue_frequency.py) 将低光 HVI、粗 HVI、原细头输出的 HV 增量一起做两次平均池化。相邻尺度相减得到轮廓和细节，结合双线性上采样可重建原信号。

- 1/4 低频使用深层解码特征，学习区域颜色偏移，并调节原低频细校正的强度。
- 1/2 中频结合原图和粗稿的明暗轮廓，修正局部颜色过渡。
- 原分辨率高频用受限增益调节已有 HV 纹理，增益在高通处理前限制到 ±15%。仅这一路在恒定色度时不会凭亮度边缘生成新纹理。

三个增量合成后加回原 HV 细校正，保持粗 I 不变。

### 3. bilateral_mapping · 双边网格映射

[网格模块](hue_bilateral.py) 在粗校正前读取低光 RGB、低光 I₂、HVI 初稿和 1/4 双分支特征，结合全局池化后预测约 1/16 分辨率的网格。每个空间位置有 8 个亮度节点，每个节点存一组 3×4 RGB 仿射增量系数。

按像素位置和低光 I₂ 做三线性插值。将 RGB 仿射增量通过可学习的 1×1 卷积投影到 HVI 残差，再叠加一条全分辨率局部补偿路径。两路分别经过 0.15 和 0.05 倍 tanh，之后才进入原粗细校正。网格使用 PyTorch 5D `grid_sample`，CUDA 反向传播可能存在细微的非确定性。

### 4. progressive_decoder · 渐进式解码

[渐进模块](hue_pyramid.py) 在 1/8、1/4、1/2 三个阶段分别预测三个通道的 HVI 更新量，每级使用 0.15 倍 tanh。后两级把上一级的累计残差放大，加到当前尺度的原始 HVI 上，再结合当前解码特征修正。

每级都把累计残差投影回 I 和 HV 特征，再进入下一次上采样。最后将 1/2 的累计更新放大到原尺寸，与主干输出相加。原粗细头继续处理最终初稿。

### 5. exposure_chroma · 曝光与色度联合

先用第一组修正粗 I，原细头根据更新后的 HVI 预测颜色增量，第二组再做分频色度校正。两个模块在同一轮前向中联合优化。该组不包含双边网格或渐进解码。与第一组比较可以观察增加分频色度的影响，与第二组比较可以观察增加多尺度曝光的影响。

## 对照与自检

如需重跑原始基线，请使用旧入口并显式指定验证集。保持种子、评测间隔和训练配方一致。使用同一个 PSNR 最优轮次的 SSIM 和 LPIPS，不要混用不同轮次的最高分。

```bash
BG_SEED=1140625143 bash experiments/run_bg_light_prior.sh train real \
  /data/LOLv2/Real_captured ./results/hue_control i2_hue_residual --eval-every 1 --lpips

bash -n experiments/run_bg_hue_reconstruction.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p '*hue*.py' -v
```

本次实现针对全网端到端训练。先前冻结主干的小规模 RGB 校准结果只用于筛选方向，不代表这五组的完整训练结果。
