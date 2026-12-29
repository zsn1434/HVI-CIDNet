# BG Sir I₂ · 用 DPCCA 替换 CIDNet 主干

这个实验固定二阶亮度 I₂ 和 BG 加性粗细校正，检验替换双分支主干后的恢复效果。训练与推理只需低光 RGB 作为模型输入，训练标签沿用配对的正常光 RGB。模型从零初始化。

**复现范围**　根据 [SIR-HVINet 论文](https://doi.org/10.1145/3767308.3835753) 第 3 节、图 3 和图 5 独立实现 DPCCA 主干。[作者仓库核对版本](https://github.com/hukkee/SIR-HVINet/tree/221a7ce559de0dd62b0d731d7f54aac2d4d78b02) 仅列出 README 和示意图。原论文用轻量 CPSTN 生成模拟红外，再由 WIF 融合。此处用 I₂ 构建输入 HVI，省去 CPSTN、WIF 和相应的融合损失。实验结果请标为 **DPCCA（按论文重建）+ I₂ + BG 粗细校正**，不能当作官方 SIR-HVINet 的复现分数。

## 快速运行

仓库根目录使用现有 BG 训练环境，直接运行一个模型，无需组名或预训练主干。默认读取 `DATA/Train`、可选的 `DATA/Val`、`DATA/Test`，每个目录包含 `Low/Normal` 或 `low/high`。LOLv1 自动识别 `our485` 和 `eval15`。可用 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 分别覆盖路径，用 `BG_PYTHON` 指定 Python。

```bash
RUN=experiments/run_bg_sir_i2.sh
OUT=./results/sir_i2
REAL=/data/LOLv2/Real_captured

# Real，两个种子分别训练，目录互不覆盖
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" --lpips

# 按需单独运行 LOLv1 和 Syn
BG_SEED=1140625143 bash "$RUN" train v1 /data/LOL "$OUT" --lpips
BG_SEED=1140625143 bash "$RUN" train syn /data/LOLv2/Synthetic "$OUT" --lpips
```

有独立验证集时，训练按验证 PSNR 保存 `best.pt`。没有验证集时只保存 `latest.pt`，训练日志中没有验证指标。若从训练集划分验证集，应同时调整 `BG_TRAIN`，确保两者没有重复图像。测试集留作最终评测。

```bash
# 中断后续训，须保持原来的种子、训练配置和数据划分
BG_SEED=1140625143 bash "$RUN" resume real "$REAL" "$OUT" --lpips

# 评测优先读取 best.pt，如果没有则读取 latest.pt
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" --lpips
```

训练记录保存在 `OUT/数据集/seed_种子/bg_sir_i2/` 下，包括 `config.json`、`metrics.jsonl` 和模型检查点。首次使用 VGG 或 LPIPS 可能需要下载特征网络权重。

## 网络如何连接

1. **输入坐标。** 沿用 [i2_additive](bg_relation.py)，以 `I₂ = sqrt(0.299 R² + 0.587 G² + 0.114 B²)` 调整 HV 的半径。两个 3×3 卷积分别读取 [H,V] 与 [I₂]，符合论文式 (2)。色度分支入口只有两个通道。
2. **双路交互。** 三个尺度先编码再解码，总共六个独立 DPCCA。每一处都并行读取同一对亮度和色度特征，解码端各路结果与同尺度编码特征融合。原 CIDNet 的 LCA 不再参与。
3. **粗细校正。** 主干输出三通道 HVI 残差。粗头在半分辨率读取原始低光 HVI 和主干残差，调整区域亮度与色度。细头在全分辨率读取原始 HVI 和粗校正后的残差，只补偿 HV。最后按 I₂ 坐标逆变换回 RGB。两级校正复用原来的代码，输出层零初始化。

### DPCCA 实现对照

| 模块 | 对应原文 | 本版实现 |
|---|---|---|
| PATH-HV | 图 5、式 (12)、(16)–(18) | 分别压缩 HV 和 I，用 HV 查询 I，分组卷积和 PixelShuffle 恢复分辨率，结果加回 HV，再由 I 引导 ABR。 |
| PATH-I | 图 5、式 (13) | 先由 I 查询 HV，然后用更新后的 I 查询该层交互前的 I。两次注意力都有残差，再由原 HV 引导 ABR，最后加回原 I。 |
| CA | 式 (15) | 分头计算通道注意力，每头学习一个温度。注意力矩阵大小为每头通道数的平方。 |
| ABR | 图 5、式 (19)–(20) | 两路分别经过 1×1、3×3、Tanh 并与各自输入相加，再逐元素相乘，经 1×1 输出。 |
| 上下采样 | 图 3、式 (11)、(14) | 各分支独立做 3×3 卷积、双线性缩放和 PReLU。 |

**自行选定的实现细节。** 论文没有给出完整超参数。这里用原分辨率、1/2、1/4 三个尺度，通道数 16、32、64，头数 1、2、4，每个编码或解码阶段各用一个 DPCCA。FCA 压缩倍率为 2，压缩和扩展用逐通道分组卷积。CA 的 Q、K 沿空间维做 L2 归一化，以控制裁剪和整图时的数值范围。跳连采用同支路拼接与 1×1 卷积。图 5 与简写公式的残差细节以图 5 为准。主干及坐标参数 732,651，粗细校正 286,406，合计 **1,019,057** 个参数。

## 怎样做对比

直接对照 [Light Prior 的 i2_base](README-bg-light-prior.md) 或 `bg_relation/i2_additive`。两者使用相同的 I₂ 和校正头。新实验同时改变了主干宽度、色度入口和交互方式，差异衡量的是整套主干的效果，不能单独归因于第二次注意力。没有加入 Hue 残差、Hue 辅助监督或检索模块。

| 数据集 | 训练方式 | 轮数 | 验证间隔 | 评测 |
|---|---|---:|---:|---|
| Real | 整图，batch 1 | 1500 | 1 | LOLv2-Real，输出增益 0.8 |
| LOLv1 | 256×256，batch 8 | 1500 | 10 | LOLv1，含 GT-mean |
| Syn | 整图，batch 1 | 500 | 10 | plain |

沿用 BG 的 Adam、初始学习率 1e-4、余弦调度和固定参考 HVI 重建损失。Real 保持 RGB 与参考 HVI 上的 VGG 感知损失，L1、SSIM 和 Edge 权重为零。与既有结果比较时保持验证划分、评测频率和种子一致。原论文对 Real 和 LOLv1 使用 400×400 裁剪，训练损失也不同。

## 快速自检

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test*bg_sir_i2.py' -v
```

若想在没有 VGG 权重时检查流程，可单独指定输出目录，使用以下命令。该配置仅用于排查训练问题。

```bash
bash experiments/run_bg_sir_i2.sh train real /data/LOLv2/Real_captured ./results/sir_check \
  --epochs 1 --workers 0 --perceptual-weight 0 --l1-weight 1
```
