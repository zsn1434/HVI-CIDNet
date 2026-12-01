# BC · 自适应亮度、频带跳连与保持亮度的解码

BC 将 AY 的逐图亮度坐标、亮度引导的双路频带跳连和分离的亮度／色度更新放入同一模型。`bc_decoder` 保留 AY 的原采样路径，用来单独测解码器。

| 入口 | 默认模型 | 参数量 | 相对 AY |
|---|---|---:|---:|
| `experiments.ay` | AY 对照 | 2,275,832 | 0 |
| `experiments.bc_decoder` | AY + 保持亮度的色度解码 | 2,280,248 | +4,416 |
| `experiments.bc` | AY + 亮度引导的频带跳连 + 保持亮度的色度解码 | 2,319,610 | +43,778 |

按模型实例的 `sum(p.numel() for p in model.parameters())` 统计。各入口的消融选项共用同一组模型参数，其中关闭路径的参数不参与当次计算。TPCNet Real 的公开结构为 2,617,563 参数。

## 三处改动

1. **亮度坐标。** AY 从低光整图缩略图预测每图一个 β，在 `maxRGB` 与加权亮度之间插值，得到 `Lβ`。输入 HVI 的色度半径也使用这一亮度。训练裁剪沿用同一整图的 β，推理只读低光 RGB。RGB 与固定 HVI 的训练监督沿用 AY。[AY](ay.py)
2. **频带跳连。** 在 I、HV 两路替换 `1/2 ↔ 1/4` 的采样。沿用 AV 的 Haar 分解及 lifting。编码将低频送入瓶颈，旁路保留三个方向的细节。解码结合 `Lβ` 的块均值和方向响应、两路跳连的频带能量、当前深层特征，预测两路各三个保留权重。保留权重乘到输入细节上，随后叠加解码特征预测的细节修正。六张权重图也供粗细色度头使用。[AV](av.py) · [BC](bc.py)
3. **亮度与色度解码。** 粗细校正的状态由亮度与归一化色度向量组成。每一级先确定该级亮度，再用独立色度更新读取该亮度、亮度增量和频带保留权重。最终从色度生成最大通道为 1 的 RGB 方向 `c`。设 `d = 1 − β + β × luma(c)`。当目标亮度 `L > d` 时，令 `t = (1 − L) / (1 − d)`，并把方向变为 `1 − t(1 − c)`。这样以满足色域所需的最小程度降低饱和度，并保留目标亮度。合成后应用所选评测协议的增益，Real 的 0.8 只执行一次。[分离解码与 RGB 合成](bc.py)

## LOLv2-Real 训练

在仓库根目录运行。将 `REAL` 改为你的数据目录，每个划分使用配对的 `Low/Normal` 或 `low/high`。以下沿用当前 Real 的 `crop400 / batch 8`、`L1=D=E=0`、`HVI=1`、`P=0.01`。Val 和 Test 都使用 `lolv2-real`，内部 α=0.8，关闭 GT-Mean。

```bash
REAL=./datasets/LOLv2/Real_captured

train_real() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "results/real_bc/$tag" \
    --crop 400 --batch-size 8 --epochs 1500 --lr 0.0001 --seed 42 --eval-every 10 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --eval-protocol lolv2-real "$@"
}

train_real bc full
```

每条训练命令使用独立目录。续训时传入相同的模型、目录和配置，再加 `--resume`。可在新目录用 `--init-af-wide 路径/best.pt` 热启动；兼容的 AF-wide 参数会载入，两路替换的采样层与新增层从各自的初始化开始。比较时使用相同初始化策略与训练预算。

```bash
python -m experiments.bc eval --checkpoint results/real_bc/full/best.pt \
  --val-dir "$REAL/Test" --eval-protocol lolv2-real --lpips
```

`best.pt` 由 Val PSNR 选出。评测时从 checkpoint 恢复模型的消融开关。LOLv1 使用 `crop256 / batch 8` 和 `lolv1 --gt-mean`，Syn 使用 `crop0 / batch 1` 和 `plain`。两者的损失系数均使用 `L1=1, D=0.5, E=50, HVI=1, P=0.01`。[各数据集训练配置](README.md#当前-lol-训练与评测配置)

## 消融命令

| 训练命令 | 比较内容 |
|---|---|
| `train_real ay ay` | ①，原 AY |
| `train_real bc av_skip --skip-mode av --decoder hvi` | AY + 普通 AV 跳连 |
| `train_real bc guided_skip --decoder hvi` | ① + ② |
| `train_real bc max_guide --skip-mode max --decoder hvi` | 在 AY 主干中，用 maxRGB 替换频带跳连的亮度提示 |
| `train_real bc_decoder decoder` | ① + ③ |
| `train_real bc_decoder decoder_clip --decoder clip` | 分离的解码头，输出直接按通道裁剪 |
| `train_real bc full` | ① + ② + ③ |
| `train_real bc full_clip --decoder clip` | 完整结构中的色域投影对照 |
| `train_real bc full_fixed --beta-mode max` | 完整结构使用原 maxRGB 坐标 |
| `train_real bc full_shared --beta-mode shared` | 完整结构学习全数据共用的 β |

`--skip-mode av` 返回原 AV 的跳连行为；色度头若启用，会读到全 1 的细节保留图。`--decoder hvi` 使用 AY 的原粗细头和逆变换。`--decoder clip` 与 `preserve` 共用分离解码，仅改变最后的 RGB 合成。如果需要在同一模型类下验证 AY 对照，可运行 `train_real bc_decoder ay_control --decoder hvi`。当前验证覆盖数值测试和小样本训练、断点读取与评测。正式 LOL 指标以各消融的实际训练为准。
