# I₂ + Hue 的颜色保护、方向分解与方向决策

三组都基于 `bg_light_prior / i2_hue_residual`，各自独立训练。三组共用 I₂、Hue 残差注入、CIDNet 双分支、LCA、粗校正和原始两通道细头。I_LCA5 维持旁路。改动集中在**粗校正之后，怎样把细头提出的 HV 变化应用到图像上**。

| 组名 | 想验证的问题 | 对低频 HV 增量的处理 | 新增参数 |
| --- | --- | --- | ---: |
| `protect` | 原图能否识别不合理的褪色 | 两个条件都成立时，按区域颜色可信度抑制减色 | 0 |
| `decompose` | 增色、减色、色相变化是否需要不同的调整幅度 | 三个独立输出头分别给向外、向内、切向分量设置增益 | 32,931 |
| `decision` | 哪些地方应保留、减弱或反转原来的径向调整 | 训练时比较三种解码结果，推理时由模型预测三个动作的概率 | 19,107 |

**建议先在同一数据集、同一种子下跑三组。** 想快速筛选时可加载已有权重再全网微调。正式对照建议保持原配方从零训练。三组都只需一个训练阶段，不需要预先计算区域标签。

## 一次启动三组

使用本仓库 `bg-brightness-coarse-fine` 分支，在仓库根目录用 Bash 运行。沿用项目已有的 PyTorch 环境，首次使用感知损失和 LPIPS 时需要 VGG19 和 AlexNet 的预训练权重。三个版本没有引入额外的外部模型。

按实际情况修改下面的路径。LOLv2 各自的根目录放 `Train`、可选的 `Val` 和 `Test`，每个子目录包含 `Low/Normal` 或 `low/high` 图像对。LOLv1 也可直接放 `our485` 与 `eval15`。不同目录结构可设置环境变量 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 分别指向相应图像对目录。

```bash
RUN=experiments/run_bg_hue_direction.sh
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1
OUT=./results/hue_direction_scratch

# 检查实际命令，不启动训练
DRY_RUN=1 BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips

# 每行依次训练 protect、decompose、decision。四行一共 12 个任务
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train v1 "$V1" "$OUT" all --lpips
```

只跑一个版本时把 `all` 替换成组名，例如 `BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" decision --lpips`。同一组若已启动，请使用续训或新的输出根目录。

| 数据集 | 轮数 | 输入 | batch | 有 Val 时评测间隔 | 评测设置 |
| --- | ---: | --- | ---: | ---: | --- |
| real | 1500 | 整图 | 1 | 1 | LOLv2-Real，输出 RGB 乘 0.8 |
| syn | 500 | 整图 | 1 | 10 | plain，无额外增益 |
| v1 | 1500 | 256 × 256 裁块 | 8 | 10 | LOLv1 饱和度门和 GT-mean |

沿用原训练器的 Adam、初始学习率 0.0001、余弦退火及双域损失。Real 默认使用感知损失，Syn 和 LOLv1 还使用 L1、SSIM 与边缘损失。三组都保留 Hue 相对明暗辅助监督，权重 `--prior-weight 0.01`。LPIPS 仅用于评测。LOLv1 的 GT-mean 是为对齐旧评测协议而执行的指标预处理，模型推理不读取 GT。

## 从已有权重开始

以下是另一套可选的短训命令。每个数据集用自己的基线权重，输出与从零训练分开。以下 10 轮和学习率 0.00001 仅供筛选，三个版本都更新全网。已有的两个权重来自早期参考 Test 选轮的实验，适合探索。

```bash
WARM=./results/hue_direction_warm
REAL_PT=weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt
SYN_PT=weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt

BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$WARM" all \
  --init-i2-hue "$REAL_PT" --epochs 10 --lr 0.00001 --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$WARM" all \
  --init-i2-hue "$SYN_PT" --epochs 10 --lr 0.00001 --lpips
```

`--init-i2-hue` 会校验基线类型、组名和权重结构。若本地没有权重，可使用仓库内的 [Real 权重](../weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt) 和 [Syn 权重](../weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt)。`--init` 是旧的原始 CIDNet 初始化选项，与 `--init-i2-hue` 不能同时使用。

## 续训与评测

```bash
# 从零训练任务意外中断后，继续同一组
BG_SEED=1140625143 bash "$RUN" resume real "$REAL" "$OUT" decision --lpips

# 上面短训的三组如中断，已启动的读取 latest.pt，尚未启动的使用初始权重
BG_SEED=2009891128 bash "$RUN" resume real "$REAL" "$WARM" all \
  --init-i2-hue "$REAL_PT" --epochs 10 --lr 0.00001 --lpips

# 评测三组
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval syn "$SYN" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval v1 "$V1" "$OUT" all --lpips

# 同一份权重，临时关闭新读出或切换到固定 0.75
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" decision --readout original --lpips
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" decision --readout fixed075 --lpips
```

输出目录为 `OUT/数据集/seed_种子/bg_hue_direction/组名/`，包含配置、`metrics.jsonl` 和 `latest.pt`。有验证集时按验证 PSNR 保存 `best.pt`。没有 Val 时不会自动用 Test 选轮，评测会回退到 `latest.pt`。续训要保留原配置，包括总轮数、学习率、数据路径、种子和辅助监督权重。单组续训不传初始化权重。

默认 `--readout model`。两个临时对照只用于评测。全网训练后主干也可能发生变化，`original` 衡量当前权重关闭新模块的效果，独立训练的 `i2_hue_residual` 仍是正式基线。

## 具体改动

### 共用的颜色分解

原细头用低光 HVI 与粗稿相对低光图的变化生成两通道增量 D。两次平均池化得到 1/4 尺度的平滑增量 L。每组只在该尺度计算相对 L 的变化量，然后用两次双线性上采样加回 D。这样保留了原来的局部项，也保留了粗稿 I₂。

以粗稿的区域 HV 方向作为轴，将 L 投影到轴上。正投影向外，倾向于增色，负投影向内，倾向于减色，余下的切向部分主要调节色相。接近灰色时径向投影平滑减弱，避免从几乎为零的颜色向量计算不可靠的方向。这些名称描述 HV 平面的局部方向，经过插值、非线性解码和限幅后，实际 RGB 饱和度变化仍需检查。

### protect · 颜色保护

这个版本实现前期的 `safe3_raw`。不额外训练方向预测器，训练时原网络仍然接收重建梯度。规则用于训练和推理。

1. 将低光 RGB 在 8 × 8 区域内平均，再计算颜色强度。用最大通道值、低光和粗稿去灰后颜色方向的一致性、周围 5 × 5 个区域的颜色一致性计算可信度。
2. 分别解码粗稿与原细头候选结果，按像素计算饱和度再取区域均值。超过一半的区域下降超过 0.03，且其中超过一半的可信度权重支持原图颜色比粗稿浓时，启动保护。每个样本独立计算。裁剪训练时统计当前裁块。
3. 可信度越高、原图与候选结果的颜色差越大，越倾向于削弱低频向内项，最多削弱 75%。向外和切向项保持不变。未触发时完全沿用原细头。

日志中的 `protection_rate` 为训练样本触发比例，`inward_attenuation` 为含未触发样本的平均削弱系数。固定 0.75 对照是将全部低频分量保留 75%，与这个规则的含义不同。

### decompose · 方向分解

在 1/4 尺度编码低光 HVI、粗稿 HVI、原细头增量、三个方向的长度以及原图可信度和颜色变化。独立的三个输出头分别调节向外、向内与切向分量。每个增益为 `1 + tanh(logit)`，初始值为 1，加载旧权重后初始输出保持一致。增益可减弱或放大已有分量，不能将其翻转。记录 `outward_gain`、`inward_gain`、`tangent_gain`。

### decision · 方向决策

每个区域输出保留、减弱和反转三个动作的概率。保留采用原径向增量，减弱采用一半，反转采用相反方向的一半。从向外反转为向内时，低频向内的反向步长最多到达粗稿颜色原点。三个动作都保留切向分量。将概率图双线性插值到 1/4 尺度后软融合三个动作，初始概率为 0.90、0.08、0.02。

仅训练时，用同一份主干与细头结果生成三种候选的实际解码颜色，比较各 8 × 8 区域与 GT 的平均饱和度差。三种误差相差不超过 1/255 时不监督。接近最优的动作优先选改动较小的那个。候选标签和判断特征停止反传，动作头通过交叉熵和最终重建损失学习。推理只计算区域概率，不计算 GT 标签和两次额外的候选解码。三组内部计算颜色证据时关闭评测门，仅在最终输出应用相应协议。

日志记录 `p_keep`、`p_weaken`、`p_reverse` 以及 `decision_valid` 和未加权的 `decision_loss`。默认 `--decision-weight 0.01`，仅对本组生效。设为 0 可关闭动作监督和额外标签计算。从零训练的原细头为零初始化，第一步可能出现 `decision_valid=0`。如果长期接近零，应先检查候选颜色有无差异。

## 自检

```bash
python -m unittest discover -s tests -p 'test_bg_hue_direction.py' -v
python -m unittest discover -s tests -p 'test_run_bg_hue_direction.py' -v
```

实现见 [模型与训练](bg_hue_direction.py)、[投影与动作监督](hue_direction.py) 和 [批量入口](run_bg_hue_direction.sh)。
