# I₂ + Hue 的曝光与颜色一致性实验

这个实验只回答一个问题。给定 B 版为当前图片算出的保护比例，利用低光颜色与候选 RGB 的关系，能否把保护更准确地分给不同区域？

| 组名 | 新增训练参数 | 做法 |
| --- | ---: | --- |
| `scene_b` | 1 | 每张图估计一个比例 b，控制撤回多少低频减色。学习正则强度 τ。 |
| `consistent` | 3 | 在 b 上重新分配保护。额外学习曝光扰动半径 ρ 和局部调整强度 λ。 |

两组沿用 `bg_light_prior / i2_hue_residual` 的 I₂、Hue 前端、双分支、LCA、粗校正和细头权重结构。I_LCA5 保持旁路。不引入外部数据、额外网络或测试时 GT。旧版 `protect` 保持不变。新模型在每次前向内部额外做三次颜色解码，主干只跑一次。

## 从零开始完整训练

在仓库根目录运行。先把下面的三个数据集路径改成本地路径。两组均可从零训练，无需先做校准或加载增强模型权重。首次运行时，感知损失和 LPIPS 分别需要 VGG19 与 AlexNet 的预训练权重。`all` 会依次训练 `scene_b` 和 `consistent`，单独跑一组时将 `all` 换成组名。

训练数据默认放在 `Train/Low` 和 `Train/Normal`，同样的结构适用于 `Val` 和 `Test`。支持 `low/high`、LOLv1 的 `our485/eval15`。以环境变量 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 指向自定义目录。没有 Val 时不按 Test 挑轮，只保存 latest.pt。两个种子请使用不同输出目录或保留默认的分种子路径。

```bash
RUN=experiments/run_bg_hue_consistency.sh
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1
OUT=./results/i2_hue_scratch

# 预览 Real 的两条命令，不启动训练
DRY_RUN=1 BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips

# Real 两个种子，LOLv1 与 Syn 各一个种子，共 8 个任务
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train v1 "$V1" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all --lpips
```

全网训练保留原始 RGB/HVI 重建和 Hue 辅助损失。Real 为整图 batch 1、1500 轮、感知损失，训练时不乘 0.8。Syn 为整图 batch 1、500 轮，LOLv1 为 256 裁剪 batch 8、1500 轮，后两者保留 L1、SSIM 和边缘项。LOLv1 的评测含饱和度门与 GT-mean，局部决策从不读取参考图。裁剪训练时 b 在裁块内部计算。

```bash
# 只在完整训练中断时使用。已启动的组读取 latest.pt，未启动的组从零开始
BG_SEED=1140625143 bash "$RUN" resume real "$REAL" "$OUT" all --lpips

# 完整训练后的评测，种子、数据集和输出目录与训练时一致
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval v1 "$V1" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval syn "$SYN" "$OUT" all --lpips
```

## 可选的冻结校准与全网微调

以下命令使用已有的 `i2_hue_residual` 权重。使用单独的输出目录，避免和从零训练的结果混淆。

```bash
RUN=experiments/run_bg_hue_consistency.sh
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1
RPT=weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt
SPT=weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt
OUT=./results/i2_hue_calibrate

# 先打印命令，不启动训练
DRY_RUN=1 BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all \
  --init-i2-hue "$RPT" --calibration-only --lr .01 --epochs 2

# 冻结整个旧模型，每个数据集依次运行 scene_b、consistent
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all \
  --init-i2-hue "$RPT" --calibration-only --lr .01 --epochs 2 --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all \
  --init-i2-hue "$SPT" --calibration-only --lr .01 --epochs 2 --eval-every 1 --lpips
```

`--calibration-only` 只更新表中的 1 或 3 个标量。优化逐图浮点 RGB 负 PSNR，loss 为负数正常。末次解码按评测协议设置输出倍率，Real 单次乘 0.8，Syn 乘 1。校准训练不使用 GT-mean，也不加载 VGG。这个模式支持直接读取 `i2_hue_residual` 权重或从该模式的 latest.pt 续训。

上面命令跑你本地的整个训练集。配套小实验每域只用了 48 张训练图，重排两次，共 96 次整图更新，Adam 初始学习率 0.05，余弦下降到 1e-7，样本顺序种子 73。脚本用的 .01 是较大全量训练集的起始建议，不能保证复现小样本数值。

### 冻结校准的评测、对照与续训

```bash
BG_SEED=2009891128 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval syn "$SYN" "$OUT" all --lpips

# 同一份 consistent 权重，逐项关掉局部机制、不确定性限制、整个保护机制
for mode in scene no_margin original fixed075; do
  BG_SEED=2009891128 bash "$RUN" eval real "$REAL" "$OUT" consistent \
    --readout "$mode" --lpips
done

# 单组续训保留之前的总轮数、数据路径、种子、学习率等，去掉初始化参数
BG_SEED=2009891128 bash "$RUN" resume real "$REAL" "$OUT" consistent \
  --calibration-only --lr .01 --epochs 2 --lpips
```

输出位于 `OUT/数据集/seed_种子/bg_hue_consistency/组名/`。评测优先用 best.pt，没有时用 latest.pt。环境变量 `BG_PYTHON` 可指定 Python 解释器。若某组已完成，不要在相同输出路径重新启动。

优先比较 `consistent` 和它自己的 `--readout scene`，二者使用同样的 τ 与主干，可分离局部变化的价值。独立的 `scene_b` 另行学习 τ。只有 consistent 支持 `no_margin`，它在计算时把 ρ 设成 0。original 完全关闭保护，fixed075 将全低频 HV 改动乘 0.75，包括非减色方向。它不等于 b=0.25。

### 全网微调

```bash
# 加载基线后全网微调。请不要沿用只训练标量的高学习率
BG_SEED=2009891128 bash "$RUN" train real "$REAL" ./results/i2_hue_warm all \
  --init-i2-hue "$RPT" --epochs 10 --lr .00001 --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" ./results/i2_hue_warm all \
  --init-i2-hue "$SPT" --epochs 10 --lr .00001 --eval-every 1 --lpips
```

## 机制与假设

1. 原细头给出两通道增量 d。取 1/4 尺度平滑项，以粗稿 HV 为轴提取朝色度原点移动的部分 u。保持粗稿 I₂ 不变。F 表示原增量的解码结果，K 表示只撤回 u 的解码结果。全部中间解码都关闭评测门控。
2. 每个 8×8 区域先均值 RGB，再算通道加权标准差与 I₂ 的比值 C。权重为 0.299、0.587、0.114。定义 D=max(C(K)−C(F),0)，E=min(D,max(C(低光)−C(F),0))。W 复用原 protect 的亮度、颜色方向和邻域一致性。整图 b=mean(WDE)/(mean(D²)+τ²)，τ 初始为 0.01。
3. 在 RGB 各通道共同缩放的假设下，低光区域的颜色比例 q=X/I₂(X) 保持不变，X 为区域平均 RGB。它等价地携带色相和饱和度信息。分母下限为 1/255。先插值 q，再乘粗稿逐像素 I₂ 得到 R。这里直接使用归一化颜色比例，不重复读取前端的 8 通道 Hue 特征。噪声、白平衡、相机曲线和通道剪切都可能使参照失效。
4. 令 v=K−F。沿 RGB 两端点连线近似 B 的候选 M=F+bv。把 R 当作不确定参照，考虑从 (1−ρ)R 到 (1+ρ)R 的共同缩放。计算 p=平均内积(R−M,v)，u₀=绝对值(平均内积(R,v))，n=平均内积(v,v)。内积先按像素算，再在通道和区域上取均值。若 p 的符号会随这段曝光变化翻转，维持 b。
5. 局部变化 t 取最坏情况下相对 b 的平方误差增量最小值对应的步长，目标为 (n+ε²)t²−2pt+2ρu₀|t|，ε=1/255。闭式解为 sign(p)·max(|p|−ρu₀,0)/(n+ε²)，限制在 [−b,1−b]。这个保证只适用于给定的亮度扰动模型和 RGB 线段，真实 HV 解码非线性，无法保证 GT 误差一定降低。
6. 令正负意见分别为 W·max(t,0) 和 W·max(−t,0)，以 n 加权后的总量记为 P 和 N。正向意见乘 N/(P+N)，负向意见乘 P/(P+N)，二者之差乘 λ 后加回 b。只有单方向意见、无可信度或无位移时保持 b。这样系数在 [0,1]，且区域网格上 n 加权的平均保护比例维持 b。最终把比例插值到 1/4 尺度后乘 u，再上采样并从 d 中减去。插值、非线性解码和限幅之后不承诺 RGB 亮度或颜色能量守恒。
7. ρ、λ 用 sigmoid 限制到 0 和 1 之间，初始为 0.1 和 0.5。候选取证路径停止梯度，最终合成与可学参数可反传，主干全网模式参与训练。日志里 protection_mean 和 protection_std 是 b 的统计量，spatial_change 是区域比例偏离 b 的平均绝对值。若它接近零且 scene 对照打平，说明局部机制没有得到实际利用。

## 自检

```bash
python -m unittest discover -s tests -p 'test_bg_hue_consistency.py' -v
```
