# BG 局部亮度校正

入口为 `python -m experiments.bg_local`。默认模型保留逐图自适应亮度、原有双分支 LCA 和区域粗校正。解码器用两个系数调整每个 2×2 块内的亮度比例。模型不包含互补观测、亲和度预测、特征扩散或引导上采样。原来的 [split_additive](README-bg-coarse-fine.md) 仍可独立训练和评测。

## 先跑 LOLv2-Real

在仓库根目录运行。每个数据目录下放置配对的 `Low/Normal` 或 `low/high`。若只有 Train 和 Test，先从训练集固定留出 Val，确保留出的图像不再用于训练。各组使用相同划分。按 Val PSNR 保存最佳轮次，留到最后再评 Test。

以下命令沿用全图、batch 1、1500 轮和 Real 内部 0.8 增益设置。请按实际目录调整 DATA。训练启用 VGG 感知损失，首次使用需准备预训练权重。LPIPS 仅在添加 `--lpips` 时加载。

```bash
set -eo pipefail
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/bg_local
SEED=1140625143

train_local() {
  local name="$1"
  shift
  python -m experiments.bg_local train \
    --train-dir "$DATA/Train" --val-dir "$DATA/Val" \
    --out "$OUT/$name/seed_$SEED" --seed "$SEED" \
    --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
    --perceptual-weight 0.01 --eval-protocol lolv2-real \
    --intensity-order 2 --beta-mode image "$@"
}

train_local joint
```

同一 shell 中继续运行以下评测命令。若只需 PSNR 和 SSIM，可去掉 `--lpips`。

```bash
RUN="$OUT/joint/seed_$SEED"
python -m experiments.bg_local eval --checkpoint "$RUN/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips
```

- 中断后运行 `train_local joint --resume`。训练器从对应目录的 `latest.pt` 恢复模型、优化器、调度器和历史记录。继续使用原来的总轮数、数据路径、损失和模型设置。评测从权重中恢复模型配置，仍需指定对应的评测协议。
- 从旧权重开始新实验可运行 `train_local from_split --init-bg /path/to/split_additive/best.pt`。支持 `bg_coarse_fine`、`bg_brightness` 和 `bg_exposure_symmetric`。原 CIDNet 裸 state_dict 则用 `train_local from_cidnet --init /path/to/best_PSNR.pth`。开始新实验时使用新目录，不带 `--resume`。
- 迁移保留主干、β 预测器、粗头和细头的 H/V 输出。对旧 split 还保留粗头适配器中对应 HVI 和初稿的六个输入通道。观测权重、旧细头的 I 输出及细节观测适配器不参与新模型。两个系数头的输出层以零初始化。迁移不继承旧优化器，也不保证复现含观测模型的输出。
- LOLv1 使用 `--eval-protocol lolv1`，如需复现此前的 GT-mean，训练验证和最终评测都加 `--gt-mean` 并单独标注。LOLv2-Synthetic 使用 `--eval-protocol plain`，可按此前设置改为 500 轮。裁剪训练使用 8 的正整数倍，β 仍从整图缩略图预测。

## 先比较哪些组

在上面的 shell 中执行。第一轮用同一颗种子、同一训练预算，后续改用相同的多颗种子复核。不要同时更改初始化和局部校正方式。

```bash
train_local contrast --local-mode contrast-only
train_local b_from_i --b-source intensity
train_local b_from_hvi --b-source hvi
train_local raw_color --no-orthogonalization
```

| 对照 | 检验的问题 |
|---|---|
| 默认 joint 与 contrast | 已有亮度对比度修正时，加入颜色方向是否有用 |
| joint 与 b_from_i | 同一颜色方向、相同预测头，b 读取跨分支消息是否优于读取交换前的亮度特征 |
| joint 与 b_from_hvi | b 读取交互结果是否优于直接读取联合分支特征 |
| joint 与 raw_color | 去除和亮度线性重合的部分是否有用 |
| `--local-mode off` 或 `color-only` | 分别关闭两个局部系数，或只保留 b |
| `--beta-mode fixed --fixed-beta 0` | 固定最大通道坐标，同时保留局部校正。在示例命令中替换 `--beta-mode image` |

`--b-source intensity` 只改变 b 的输入，仍会用到颜色方向。若要彻底关闭新增的颜色项，使用 `--local-mode contrast-only`。这些分组均保留主干的双向交互。需要对比原有自由残差细头时，使用旧入口 `experiments.bg_coarse_fine train` 并加 `--ablation no_observations`，统一训练参数与随机种子。

## 查看两个系数的实际作用

```bash
python -m experiments.bg_local_analysis --checkpoint "$RUN/best.pt" \
  --val-dir "$DATA/Val" --eval-protocol lolv2-real \
  --out "$RUN/local_val.json"
```

该命令对每张图只运行一次主干，固定粗校正和 H/V 输出，分别计算关闭局部修正（off）、只用 a、只用 b 和该权重实际配置（model）的结果。JSON 包含逐图记录和等权均值，输出文件应使用新路径。训练时已关闭的系数保持为零。

- `a_abs`、`b_abs` 是两张系数图的平均绝对值。`floor_fraction` 记录粗亮度低于正值下限的比例，过高时需检查暗部塌陷。`max_mean_drift` 是每张图上完整块的最大亮度均值偏差，参照为设置下限后的初稿。
- `*_within_mae` 和 `*_across_mae` 分别统计块内、跨块相邻像素的 MaxRGB 有符号梯度误差。`*_rgb_mae` 统计 RGB 平均绝对误差。三者都按 0–255 浮点刻度计算，越低越好。诊断不使用 GT-mean。仅有块内改善时应检查跨块接缝。
- 该诊断衡量同一组权重对两个系数的依赖。独立训练对照才能检验模型改动是否带来稳定收益。

## 模型计算

沿用 [几何插值亮度](README-bg-brightness.md)，默认 $r=2$，也可指定 0.5、1、3、4。对非黑像素有

$$
M=\max(R,G,B),\qquad I_r=(0.299R^r+0.587G^r+0.114B^r)^{1/r},
\qquad I_\beta=M(I_r/M)^\beta.
$$

令 $D_B$ 表示减去所在 2×2 块的均值。亮度方向为 $L=D_B\log I_\beta$。颜色方向来自 $\partial\log I_\beta/\partial\beta=\log(I_r/M)$。纯黑处把比值设为 1。为减少重复修正，逐块计算

$$
C=D_B\log(I_r/M),\qquad
C^\perp=C-L\frac{\langle L,C\rangle}{\langle L,L\rangle}.
$$

当块内 $L$ 的均方值不超过 $10^{-8}$ 时，保留中心化后的 $C$。该投影只移除线性重合部分。原来的 `I_LCA6` 保留 Q、K、V 及前馈层计算，并可返回残差相加前的 CAB 输出。两个轻量卷积头分别读入本次交换前的亮度特征和 CAB 输出，经 tanh 给每块产生 a、b。每个头只用一次 3×3 卷积、SiLU 和一次 1×1 卷积。

原粗头对区域亮度做加性校正，双线性上采样后修正块均值。记其亮度结果为 $P$，令 $P_i^+=\max(P_i,10^{-6})$。细头保留 H/V 两通道，亮度由下式恢复。

$$
s_i=a_B L_i+b_B C_i^\perp,\qquad
\hat I_i=\left(\sum_{j\in B}P_j^+\right)
\operatorname{softmax}_{i\in B}(\log P_i^++s_i).
$$

块内四个位置共享一次归一化。两个系数为零时恢复 $P^+$。保持均值的性质仅对解码和限幅前的 I 坐标成立。2×2 边界以输入左上角为原点。

训练采用原 RGB/HVI 重建目标。默认粗头平均残差监督为 0.1，细节有符号梯度监督为 0.05，4×4 区域均值监督为 0.1。细节预测为 $\hat I-P^+$，目标为 $D_B(I_\beta^{GT}-P^+)$，目标构造停止梯度。可选 `--preclamp-i-weight` 对未设置下限的 $P$ 增加直接监督，默认 0。若整块亮度长期小于下限，这一项可向原始初稿提供梯度。

## BG Local Gamma

新入口为 `python -m experiments.bg_local_gamma`。用同一份数据划分、随机种子和训练预算，与上面的 `joint` 比较。这个实验只改变饱和度坐标。原来的亮度公式、色相角、暗部收缩、LCA、2×2 亮度分配和损失均保留。

β 和 γ 共用整图 64×64 缩略图的特征。新增的 `gamma_out` 使用一个 48→1 的卷积和偏置，共 49 个参数。每张图只预测一个 γ，裁剪训练仍使用整图上下文。预测头零初始化，初始 γ 为 1。

$$
\gamma=2^{\tanh z},\qquad S_\gamma=1-(1-S)^\gamma,\qquad
(H,V)=D_k(I_\beta) S_\gamma (\cos\theta,\sin\theta).
$$

解码时使用同一张图的 γ，先去掉输出亮度对应的收缩系数，再用 $S=1-(1-S_\gamma)^{1/\gamma}$ 恢复饱和度。LOLv1 的饱和度增益在逆映射之后施加。训练时 HVI 损失沿用固定参考坐标。γ 控制网络内部的颜色表示，不直接给输出图加饱和度。

### 训练与评测

以下命令可在仓库根目录独立运行。数据目录结构、验证集划分与上面的 Real 实验一致。首次使用 VGG 感知损失需准备预训练权重。

```bash
DATA=./datasets/LOLv2/Real_captured
SEED=1140625143
GAMMA_RUN="./results/real/bg_local_gamma/joint/seed_$SEED"

python -m experiments.bg_local_gamma train \
  --train-dir "$DATA/Train" --val-dir "$DATA/Val" \
  --out "$GAMMA_RUN" --seed "$SEED" --crop 0 --batch-size 1 \
  --epochs 1500 --eval-every 10 --lr 0.0001 \
  --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
  --perceptual-weight 0.01 --eval-protocol lolv2-real \
  --intensity-order 2 --beta-mode image --local-mode joint

python -m experiments.bg_local_gamma eval --checkpoint "$GAMMA_RUN/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips

python -m experiments.bg_local_analysis --checkpoint "$GAMMA_RUN/best.pt" \
  --val-dir "$DATA/Val" --eval-protocol lolv2-real --out "$GAMMA_RUN/gamma_val.json"
```

- **从旧版启动**。在训练命令末尾加 `--init-bg-local /path/to/bg_local/best.pt`，使用新的输出目录。该选项只加载原 `bg_local` 的模型权重。请保持原来的亮度阶数、β 模式和局部校正设置。旧实验的优化器和轮数不会带入。
- **继续训练**。使用本次 `bg_local_gamma` 的输出目录和相同训练参数，加 `--resume`，去掉初始化选项。
- **查看 γ**。诊断 JSON 的 `images` 包含每张图的 β、γ 与局部校正统计，`mean.gamma` 为图像均值。再次运行需更换 JSON 路径。`--shuffle-beta` 只打乱 β，仍用当前图像预测 γ。
- **切换数据集**。沿用原 `bg_local` 的训练配置。LOLv1 验证和评测使用 `--eval-protocol lolv1`，按原实验决定是否加 `--gt-mean`。Synthetic 使用 `--eval-protocol plain`。两个数据集均恢复各自的损失权重。

## 本地回归检查

```bash
python -m unittest discover -s tests -p 'test_bg_local*.py' -v
```

测试覆盖亮度坐标导数、正交投影、退化块、均值保持、梯度、跨分支输出复用、旧权重迁移和跨块误差统计。Gamma 测试另检查初始化一致性、色相保持、逆变换、评测门控和端点梯度。
