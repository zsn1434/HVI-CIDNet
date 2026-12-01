# AF-wide 后续实验 AY、AZ、BA、BB

四个入口可独立训练。优先验证亮度坐标可运行 AY；已有 AF-wide Real 权重时，AZ 可以先估计步幅选择的提升空间。BA 的重投影版本需要先拟合退化曲线。BB 使用同一张低光图作为检索来源。另提供 AY×AW，便于在相同监督下分开测量坐标与解码更新的贡献。

| 入口 | 主要改动 | 总参数 | 相对 AF-wide |
|---|---|---:|---:|
| [ay](ay.py) | 可逆亮度坐标，在最大通道与加权亮度之间插值 | 2,275,832 | +14,737 |
| [az](az.py) | 以小块为单位选择 AF-wide 细头的 HVI 残差步幅 | 2,285,911 | +24,816 |
| [ba](ba.py) | 以低光观测与候选重投影之差更新 1/4 尺度解码特征 | 2,323,127 | +62,032 |
| [bb](bb.py) | 暗区查询同图可靠区域，匹配成功时向 HV 路引入色度特征 | 2,344,618 | +83,523 |
| [ay_aw](ay_aw.py) | 在 AY 的亮度坐标上执行 AW 的亮度先行、色度校准更新 | 2,323,388 | +62,293 |

按默认模型的 `sum(p.numel() for p in model.parameters())` 实例计数，BA 包含冻结的 10,336 个曲线参数。AF-wide 为 2,261,095，TPCNet Real 为 2,617,563。实际 PSNR、SSIM、LPIPS 应以各自正式训练的权重评测。

## 启动 LOLv2-Real 实验

在仓库根目录运行下列 Bash 命令。将 `REAL` 改为自己的数据路径，`AF` 指向该数据集的 AF-wide 训练器 checkpoint。每个划分包含配对的 `Low/Normal` 或 `low/high`；只有官方 Train/Test 时，可固定从 Train 留出 Val。云环境可运行 `source /workspace/.hvi-venv/bin/activate` 并设置 `export TORCH_HOME=/workspace/.cache/hvi-torch`，使用已缓存的 VGG 和 AlexNet 权重。

```bash
REAL=./datasets/LOLv2/Real_captured
AF=./results/real/af_wide/best.pt
CURVE=./results/real/ba_curve.pt

train_real() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "results/real/$tag" \
    --eval-protocol lolv2-real --crop 400 --batch-size 8 --lr 0.0001 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --epochs 1500 --eval-every 10 --seed 42 "$@"
}
```

以下是五个独立入口。AY、BB、AY×AW 的示例从头训练。AZ 示例从 AF-wide 启动，在同一个 1500 轮计划内先训选择器 20 轮，再联合训练。BA 的两条命令按顺序运行。

```bash
train_real ay ay
train_real az az --init-af-wide "$AF" --freeze-epochs 20
python -m experiments.ba_curve fit --train-dir "$REAL/Train" --out "$CURVE" --epochs 20
train_real ba ba --curve-checkpoint "$CURVE"
train_real bb bb
train_real ay_aw ay_aw
```

热启动可以给每个新的训练目录追加 `--init-af-wide "$AF"`。做横向比较时统一初始化、训练预算、划分和选模规则。Real 验证及测试使用 `gated2`、固定内部增益 0.8，关闭 GT-Mean。Real 的基础目标使用 RGB 和 HVI 域的 VGG 感知损失，L1、SSIM 和边缘权重均为 0。LOLv1 和 Syn 的裁剪、损失权重和协议见[当前 LOL 训练与评测配置](README.md#当前-lol-训练与评测配置)。BA 的曲线使用对应数据集的 Train 拟合。

## AY 与 AY×AW · 亮度如何定义、改变亮度后颜色如何更新

AY 使用 `L = (1−β)·maxRGB + β·(0.299R + 0.587G + 0.114B)`，保留 HVI 的色相、饱和度表示，并以 L 决定 HV 的半径。解码时先求最大通道为 1 的 RGB 方向 c，再求 `RGB = L·c / (1−β + β·luma(c))`，最后处理输出范围和评测增益。编码和解码共用从低光输入得到的 β。训练裁剪读取经同一翻转的整幅低光缩略图；推理读取当前整幅输入。四种模式都使用固定 k=0.2 的原 HVI 变换计算辅助损失，避免坐标的改变同时改变监督。这个设置与旧 AF-wide 训练器使用模型自身 k 的辅助损失有差别，建议用下面的 max 组作直接对照。

- `max` 固定 β=0，走原 HVI 编解码。
- `luma` 固定 β=1，仍保留 HVI 色度表示。
- `shared` 学习一个跨图共享的 β。
- `image` 根据每张低光图的缩略图预测 β，默认使用此项。

四格实验使用相同的训练划分、种子和损失。已有默认 AY 和 AY×AW 结果时，只需补跑两个 max 组。

```bash
train_real ay ay_max --beta-mode max
train_real ay ay_image --beta-mode image
train_real ay_aw ay_aw_max --beta-mode max
train_real ay_aw ay_aw_image --beta-mode image

train_real ay ay_luma --beta-mode luma
train_real ay ay_shared --beta-mode shared
```

组合入口还支持 `--chroma-mode learned` 来单独关闭 AW 的解析色度更新。

## AZ · 先估计步幅上限，再训练选择器

先用已有 AF-wide 权重在 **Val** 做诊断。工具读入每张图的粗校正状态与细头增量，分别应用 0、0.5、1、1.5 倍步幅，将结果按固定 Real 协议转换为 8 位 RGB。每个 16×16 块用 GT 选择平方误差最小的步幅，然后计算整图 PSNR。边界块只计原图像素。输出包含每个固定步幅的平均 PSNR、全验证集最佳公共步幅、块级 oracle PSNR，以及两者的差。Oracle 使用了 GT，只用于测量这四个候选的上限。

```bash
python -m experiments.az_oracle --checkpoint "$AF" --val-dir "$REAL/Val" \
  --eval-protocol lolv2-real --block 16
```

训练版选择器只读低光 HVI、粗校正状态和拟议增量。训练用同一套候选产生块标签，默认在原始重建目标上增加权重 0.1 的交叉熵；推理使用硬选择，初始化平票时取步幅 1。训练通过 straight-through 梯度更新选择器。可用 `--step-weight 0` 关闭块标签监督，或 `--freeze-epochs 0` 从第一轮开始联合训练。冻结阶段需要 AF-wide 训练权重。比较 oracle 和 AZ 时请对齐 `--block`、验证划分、协议和源权重。若 AF-wide 源权重属于 residual-only 对照，训练 AZ 时也加 `--residual-only`；oracle 会自动读取该设置。

## BA · 拟合曲线，检查排序，再训练增强模型

曲线编码器只读取整幅低光图的 64×64 缩略图，输出八段单调分段线性曲线的增量。拟合目标是在 1/4 尺度把正常曝光亮度映回实测低光亮度。训练完成后将曲线冻结；后续主干在解码时把候选 HVI 转成内部 RGB，用预测的低光亮度与观测的差来更新 I/HV 两路。最终输出时执行一次数据集对应的增益。

用 Val 的成对图检查曲线能否判断候选增强结果的好坏。工具从 GT 构造正常、整体偏亮／暗、局部渐变的七个候选，比较 RGB MSE 排序与重投影误差排序。它同时报告在同一 Train 上拟合的单一线性增益的排序一致率。GT 排序相同的候选对不计，代理分数打平计半分。这个诊断衡量曝光扰动的排序能力。

```bash
python -m experiments.ba_curve rank --checkpoint "$CURVE" --val-dir "$REAL/Val"

train_real ba ba_state --feedback-mode state
train_real ba ba_local --feedback-mode local
```

`state` 反馈观察到的低光和当前候选，`local` 使用同宽的局部特征更新。这两个对照可直接训练。默认 `reproject` 在首次训练时用 `--curve-checkpoint` 载入曲线；主模型 checkpoint 保存曲线权重，之后在另一台机器续训或测试也能直接恢复。

## BB · 验证匹配位置是否真的提供了颜色信息

在 1/4 尺度，模型从最多 8×8 个网格中选取同图较亮且未饱和的候选位置，并按原始输入筛除接近全黑的区域。暗区用 I/HV 结构特征检索最多四个候选，要求正向相似度达标且接近该候选的最佳反向匹配。匹配通过后才更新该位置的 HV 特征；无合格候选时跳过更新。亮度解码特征仍由原分支产生。

```bash
train_real bb bb_shuffled --match-mode shuffled
train_real bb bb_off --match-mode off
```

`shuffled` 保留查询、键、匹配位置与置信度，在宽度 0.05 的同亮度区间内轮换有效候选的值；区间内只有一个候选时保持原值。`off` 跳过检索。对照均用相同初始化和训练预算。

## 设计参考

AY 探索低光增强中的亮度坐标选择，相关的固定亮度问题也出现在着色任务中。AZ 将复原决策具体化为四个可验证的 HVI 更新步幅。BA 用配对数据学习退化一致性，BB 将参考检索限定在同一幅图内。下列工作分别提供相关问题背景，本仓库的四个模型及参数量见上表。[Beyond Fixed Luminance，ECCV 2026](https://eccv.ecva.net/virtual/2026/poster/3712) · [FAPE-IR，CVPR 2026](https://arxiv.org/abs/2511.14099) · [ZeroIDIR，CVPR 2026](https://arxiv.org/abs/2605.11435) · [参考式遥感超分，ECCV 2026](https://eccv.ecva.net/virtual/2026/poster/5910)

## 续训与正式评测

```bash
# 重复原训练配置，保留消融和冻结轮数，追加 --resume
train_real az az --freeze-epochs 20 --resume
train_real ba ba --resume

# 用 Val 选出的同一 checkpoint 在 Test 计算 PSNR、SSIM、LPIPS
MODEL=ay
TAG=ay
python -m "experiments.$MODEL" eval --checkpoint "results/real/$TAG/best.pt" \
  --val-dir "$REAL/Test" --eval-protocol lolv2-real --lpips
```

`best.pt` 按 Val 的 PSNR 选择，`latest.pt` 保存续训状态。测试从 checkpoint 恢复模型的消融模式，评测协议由命令指定。`python -m unittest discover -s tests` 可检查坐标往返、oracle 边界计分、冻结切换、曲线单调性、检索回退和参数量。
