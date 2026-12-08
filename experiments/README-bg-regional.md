# BG 区域补光协调

训练和评测入口为 `experiments.bg_regional`。模型沿用 `bg_exposure` 的逐图 β、双尺度传播、普通 CIDNet 跳连和 HVI 粗细校正。

## 结构

1. **逐图亮度坐标**。低光整图预测 β，输入 HVI、互补观测的亮度、目标亮度和 RGB 逆变换使用同一个 β。
2. **双观测引导的传播**。1/2 尺度权重参与编码和粗校正上采样。1/4 尺度继续用双观测的共同边缘权重和学习到的共享权重，调节亮度特征的传播。
3. **区域补光协调**。将粗、细头的 I 通道校正相加，对每个 4×4 块求平均，用编码端的 1/4 尺度亮度权重做一步四邻域扩散。取扩散前后的差，乘传播强度后加回该块的每个像素。细头可以继续纠正区域曝光，因为它的区域均值也进入了协调过程。

每块只加同一个亮度偏移，因此逆变换和截断前，同一块内任意两个位置的亮度差保持一致。协调只作用于 I。这个性质只涉及同一 4×4 块，评测时可额外检查相邻块交界。

## 从随机初始化训练

将 `REAL` 指向含 `Train`、`Val` 和 `Test` 的 LOLv2-Real 目录。每个划分接受配对的 `Low/Normal` 或 `low/high`。从仓库根目录运行。

```bash
REAL=./datasets/LOLv2/Real_captured
OUT=./results/real_current/bg_regional

python -m experiments.bg_regional train \
  --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "$OUT" \
  --crop 400 --batch-size 8 --epochs 1500 --eval-every 10 --lr 0.0001 --seed 42 \
  --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
  --regional-strength 0.25 --region-mean-weight 0.1 --eval-protocol lolv2-real
```

上述命令随机初始化增强模型。训练直接用配对 GT，在同一张图的 β 坐标下，计算 GT 亮度减去当前主干的初稿亮度。与 `bg_exposure` 一样，相邻区域待补亮度越接近，对应的共享软标签越高。计算标签时，初稿和 β 均停止梯度。基础目标沿用 Real 的预训练 VGG 感知损失，另用截断前的 4×4 平均 I 做 Smooth L1 区域监督。

默认共享监督权重为 `--affinity-weight 0.01`，软标签温度是 `--affinity-temperature 0.05`。区域监督权重 `0.1` 和传播强度 `0.25` 是实验起点。

## 评测、续训与对照

```bash
python -m experiments.bg_regional eval \
  --checkpoint "$OUT/best.pt" --val-dir "$REAL/Test" --eval-protocol lolv2-real --lpips
```

验证集 PSNR 用于选择 `best.pt`。按原命令和原参数加 `--resume`，从同目录的 `latest.pt` 续训。评测读取 checkpoint 中的传播强度。Real 协议使用内部增益 `α=0.8`，关闭 GT-Mean。

对照组从头训练，沿用相同种子、区域监督和训练预算，将 `--regional-strength` 改为 `0` 并使用单独的输出目录。两组区别是最终区域协调。除 PSNR、SSIM、LPIPS，可在相同暗块上检查输出与 GT 的区域平均亮度误差，以及 4×4 块交界的亮度变化。
