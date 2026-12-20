# BG 互补观测与粗细校正

无互补观测、由 I_LCA6 引导的独立版本见 [BG 局部亮度校正](README-bg-local.md)。下文仍对应原有实验。

入口为 `python -m experiments.bg_coarse_fine`。默认采用几何插值亮度 $I=M^{1-\beta}I_2^\beta$ 和加性亮度残差。复用对称 BG 的 CIDNet 主干、双向 LCA、粗细头和引导上采样。新增的两个观测适配器只输出 I 通道修正，共增加 3,522 个参数。原亮度消融可单独运行。[自适应亮度实验](README-bg-brightness.md)

## 观测与校正目标

1. 对每个 2×2 RGB 块沿两条对角线分别取均值，再转换到与主干相同的亮度坐标及两路色差。粗头读取 $\mu=(A+B)/2$。细头读取 $|\delta|=|(A-B)/2|$，以及块内横纵两个方向的平均梯度、局部能量和一致性。对一对同方向差分 $g_1,g_2$，局部平均记作 $\langle\cdot\rangle$，一致性为 $\langle g_1g_2\rangle/(\langle(g_1^2+g_2^2)/2\rangle+10^{-6})$。分别提供能量和一致性，使细头能区分弱响应和相互冲突的强响应。两份观测的分歧同时可能来自纹理、采样相位和噪声。
2. 设 $P$ 是主干初稿的 I 分量，$T$ 是用低光图预测的同一个 $\beta$ 从 GT 计算的 I 分量。默认补光目标为 $R=T-P$。粗头在半分辨率上拟合 $D(R)$，其中 $D$ 是 2×2 平均池化。若原引导上采样给出 $Z$，实际粗亮度补偿采用 $Z+U(R_c-D(Z))$。$U$ 是 2×2 最近邻复制，因此每个块的平均补偿精确等于预测的 $R_c$。
3. 细头读取粗校正后的状态。其 I 补偿经过 $R_f\leftarrow R_f-U(D(R_f))$，并用水平、垂直有符号梯度拟合去除块均值后的剩余误差。梯度损失覆盖块内及跨块邻接。计算监督目标时对初稿、$\beta$ 和粗补偿停止梯度，主重建损失继续端到端训练。在线性 I 中，细头只重新分配块内明暗。相对于主干初稿，解码前的块平均亮度改变量由粗头决定。HV 的校正仍由原有输出通道负责。

对数对照使用 $R=\log((T+\varepsilon)/(\max(P,0)+\varepsilon))$，其中 $\varepsilon=1/255$。两个头预测对数增益，按 $(\max(P,0)+\varepsilon)\exp(R_c^{\uparrow}+R_f)-\varepsilon$ 恢复 I。实现将增益限制在 $[1/32,32]$，避免超暗值产生无界放大。粗细分解约束作用于限幅前的对数增益，此时细头保持块内增益的几何平均值。HVI 坐标上的增益用于描述相对亮度校正。

亲和监督沿用现有邻域共享目标 $\exp(-|D_s(R)_i-D_s(R)_j|/\tau)$，$D_s$ 分别为 2×2 和 4×4 平均池化。默认使用当前恢复空间作为标签。`--affinity-target` 可以独立选择 `additive` 或 `log`，用来区分恢复空间和亲和监督的作用。加性与对数标签的温度默认分别为 `0.05` 和 `0.25`。

## 训练和评测

在仓库根目录使用原项目的 Python 环境。`Train`、`Val`、`Test` 各自包含 `Low/Normal` 或 `low/high`。若只有官方训练和测试划分，可从 Train 固定留出一份 Val，并保证所有组共用划分。训练按 Val PSNR 选择 `best.pt`，最终在 Test 用相同协议评测。

```bash
set -eo pipefail
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/bg_coarse_fine
SEED=42

train_bg_coarse_fine_group() {
  local name=$1
  shift
  python -m experiments.bg_coarse_fine train \
    --train-dir "$DATA/Train" --val-dir "$DATA/Val" --out "$OUT/$name/seed_$SEED" \
    --interpolation geometric --intensity-order 2 --seed "$SEED" \
    --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --eval-protocol lolv2-real "$@"
}

train_bg_coarse_fine_group legacy --correction-mode legacy
train_bg_coarse_fine_group split_unguided --correction-guidance none
train_bg_coarse_fine_group split_additive

python -m experiments.bg_coarse_fine eval \
  --checkpoint "$OUT/split_additive/seed_$SEED/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips
```

初次比较可固定一个种子跑通上述三组，再补齐相同的多颗种子。全图训练使用 batch 1，裁剪训练需将 `--crop` 设为 8 的倍数。评测从 checkpoint 读取模型配置。LOLv2-Real 的命名协议使用内部 0.8 增益，默认关闭 GT-mean。LOLv1 和 LOLv2-Synthetic 分别使用 `lolv1` 和 `plain`，并把数据路径换成对应划分。

`--init-bg /path/to/best.pt` 可以从 `bg_brightness` 或 `bg_exposure_symmetric` 复制已有权重。两个观测适配器的最后一层以零初始化。用旧对称 BG 权重复现原版时，选择 `--correction-mode legacy --interpolation arithmetic --intensity-order 1`。与已有几何亮度权重对照时，亮度参数应与该 checkpoint 一致。续训沿用原训练参数、输出路径和总轮数，追加 `--resume` 并去掉初始化参数。

## 消融

| 组别 | 参数或对照 |
|---|---|
| 现有校正头 | `--correction-mode legacy` 复用原粗细头及原始上采样逻辑 |
| 两级显式分工 | 默认 `--correction-mode split` |
| 校正头观测输入 | `--correction-guidance none`、`coarse`、`fine`、`both` 使用相同的适配器，关闭的观测通道置零。亲和分支仍使用原来的观测输入 |
| 区域均值一致性 | `--no-mean-correction` 恢复原来的上采样，细头投影照常生效 |
| 细头投影 | `--no-fine-projection` 允许细头调整块均值 |
| 辅助目标 | `--coarse-loss-weight 0` 或 `--fine-gradient-weight 0`，默认权重分别为 `0.1` 和 `0.05` |
| 粗细头的贡献 | `--correction-mode coarse-only`、`fine-only`，或 `--ablation no_heads`。仅细头组默认只修正块内变化 |
| 原特征传播 | `--no-feature-propagation` 关闭双向特征扩散并保留粗头的引导上采样和亲和监督。已有 `--encoder-only` 可单独关掉解码传播 |
| 整体互补观测 | `--ablation no_observations` 同时关掉观测输入、亲和监督及其引导和扩散 |

在配对对照下，可以先单独改变恢复空间，再改变亲和监督。下面两组可与上面的 `split_additive` 比较。

```bash
train_bg_coarse_fine_group log_residual --residual-space log --affinity-target additive
train_bg_coarse_fine_group log_residual_and_affinity --residual-space log --affinity-target log
```

已验证老校正路径在同一权重下复现 `bg_brightness` 的输出，粗校正和细校正的块均值在数值误差内满足约束。最终指标需使用真实配对数据测量。
