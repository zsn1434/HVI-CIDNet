# BG 亮度先验 · I₂ 与 Hue 残差实验

## 单独运行 `i2_hue_residual`

本组验证一个问题。保留 I₂ 对三个通道的亮度建模后，Hue 特征能否进一步改善恢复？模型从零训练，参数量与 `hue_residual` 相同，均为 2,264,828。无需先跑下面的两批实验。

- 用 `I₂ = sqrt(0.299 R² + 0.587 G² + 0.114 B²)` 构建亮度。HVI 编码按 I₂ 调整 HV 半径并保留色相，RGB 逆变换按同一坐标还原通道尺度。主干残差与粗细校正共享这份低光 HVI。
- 由低光 RGB 提取 8 通道 Hue 特征，与 I₂ 经过首层卷积得到的 36 通道特征拼接，经两层 1×1 卷积和中间的 SiLU 预测补偿量，再加回亮度特征。补偿末层零初始化，同种子下初始输出与 `i2_base` 一致。
- 保留原有 LCA、加性粗细校正、重建损失采用的参考 HVI，以及权重为 0.01 的 Hue 相对明暗辅助监督。推理只需低光 RGB。

在仓库根目录运行。默认数据目录包含 `Train`、`Val`、`Test`，各自包含 `Low/Normal` 或 `low/high`。独立验证集在其他位置时设置 `BG_VAL`。若只有训练集和测试集，先从训练集留出验证对，避免用测试集挑选轮次。

```bash
RUN=experiments/run_bg_light_prior.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/light_prior
export BG_SEED=1140625143

bash "$RUN" train real "$DATA" "$OUT" i2_hue_residual --eval-every 1 --lpips
# 中断续训时将 train 改为 resume，并保持相同的训练配置。
bash "$RUN" eval real "$DATA" "$OUT" i2_hue_residual --lpips
```

第二个 Real 种子设为 `BG_SEED=2009891128`。换用 LOLv1 或 LOLv2-Synthetic 时，修改数据根目录，将 `real` 换成 `v1` 或 `syn`，去掉 `--eval-every 1` 即可每 10 轮验证。LOLv1 的训练目录若名为 `our485`，用 `BG_TRAIN` 指向实际训练子集。

| 同设置对照组 | 亮度坐标 | Hue 残差 | 与新组对比可检验的问题 |
|---|---|---|---|
| `hue_residual` | MaxRGB | 有 | 将完整亮度坐标换成 I₂ 是否有收益 |
| `i2_base` | I₂ | 无 | Hue 残差与辅助监督合起来是否有额外收益 |

只看 Hue 残差本身的作用时，在独立输出目录运行 `i2_hue_residual --prior-weight 0`，再与 `i2_base` 对比。新组独立保存，原有 `stage1`、`stage2_*` 和 `controls` 的组别保持不变。

## 原有两批六组实验

第一批固定 Hue，比三种 I 分支注入方式。第二批选第一批验证集上合适的方式，补跑 Gray、Adapt 和 Boundary。沿用第一批同一方式的 Hue 结果，不加载 Hue 权重。**每个新组都从零训练，六组无需 Response 权重、离线建库或额外数据。**

这两批沿用 [BG Relation](README-bg-relation.md) 的 `max_additive`、原始跳连和加性粗细校正。保留 MaxRGB 定义的原始 HVI、HV 输入、残差基准和逆变换，只改 I 分支入口。粗头仍校正 I 和 HV，细头只校正 HV，`I_LCA5` 仍旁路。不加双观测和关系投票。

## 先跑第一批

在仓库根目录，使用现有 BG 的 Python 环境。训练、验证、测试默认对应 `$DATA/Train`、`$DATA/Val`、`$DATA/Test`，每个目录下有 `Low/Normal` 或 `low/high`。若只有 Train 和 Test，先从 Train 划出独立验证集，并从训练样本中排除验证对。不要用 Test 挑轮次和注入方式。

```bash
RUN=experiments/run_bg_light_prior.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/light_prior
export BG_SEED=1140625143

bash "$RUN" train real "$DATA" "$OUT" stage1 --lpips
```

| 组 | 先验加在哪里 | 参数量 |
|---|---|---:|
| `hue_replace` | 峰值图和 8 通道先验生成一张新亮度图，送入原来的单通道卷积 | 2,264,857 |
| `hue_concat` | 拼接峰值图和先验，第一层从 1→36 改为 9→36 | 2,264,792 |
| `hue_residual` | 先做原来 1→36 的卷积，再由这 36 通道与先验预测 36 通道的补偿量并相加 | 2,264,828 |

三组的亮度入口从相同的 MaxRGB 映射开始。同一种子下，公共主干和 Hue 编码器初始参数一致。Replace 用 `clamp(M × (1 + tanh(δ)), 0, 1)` 约束单通道结果，黑色不受偏置影响。Replace 和 Residual 的补偿末层采用零初始化，Concat 继承原始峰值卷积核，新增的 8 个输入通道权重从零开始学习。

## 看验证结果，选一种方式跑第二批

每组的 `metrics.jsonl` 会逐轮记录训练损失以及验证轮的 PSNR、SSIM 和可选 LPIPS。用相同训练预算、评测协议和随机种子比较。下例按验证 PSNR 取每组最好的一轮，同时列出这一轮的其他指标。

```bash
python - "$OUT/real/seed_$BG_SEED/bg_light_prior" <<'PY'
import json, pathlib, sys
for path in sorted(pathlib.Path(sys.argv[1]).glob('*/metrics.jsonl')):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    best = max((row for row in rows if 'psnr' in row), key=lambda row: row['psnr'], default=None)
    print(path.parent.name, best or '等待首次验证')
PY
```

假设选中 Residual，在同一个终端继续执行下列命令。若选中另两种方式，将 `METHOD` 改成 `replace` 或 `concat`。只运行对应的一批，脚本不会自动按测试集挑选。

```bash
METHOD=residual
bash "$RUN" train real "$DATA" "$OUT" "stage2_$METHOD" --lpips
```

| 先验 | 从低光图提取的信息 | 额外监督 |
|---|---|---|
| `hue` | RGB 减去三通道最小值，再除以通道跨度，另加一个饱和度通道。用 1×1 卷积编码 | 预测亮度图，比较局部相对明暗 |
| `gray` | OpenCV `cv2.decolor` 保色差灰度图。CPU 在裁剪、翻转和补边后逐张计算，推理时自动生成 | 无 |
| `adapt` | 线性 sRGB 相对亮度与 σ=2、10 的高斯背景和图像均值分别计算视觉适应响应，保留三张图 | 无 |
| `boundary` | MaxRGB、它的右向和下向差分、RGB 通道占比的右向和下向差分，共 9 通道 | 预测两个方向的局部明暗变化 |

每种先验都生成 8 通道特征。Gray、Adapt、Boundary 使用两层 3×3 卷积。Gray 在小于 3 像素或去色结果退化为常量时回退到 OpenCV 标准灰度。Adapt 的三张图各自采用 `L / (L + 背景 + 0.00030353)`。训练用裁剪时，背景均值取自当前裁剪。

**训练时的 GT 用途。** 所有组共用原有重建损失。Hue 和 Boundary 额外使用由正常光 sRGB 计算的 CIE L*，缩放到 [0,1]。只在训练阶段读取标签。前向推理只传低光 RGB，GT-mean 仅在 LOLv1 的最终计分时使用。

- Hue 的训练读出头将预测亮度限定在输入像素的 RGB 最小值与最大值之间，灰色保持不变。比较相距 3 像素的 3×3 区域均值。读出头与 Replace 的单通道入口分别承担监督与增强任务。
- Boundary 的读出头直接预测相邻像素向右、向下的有符号明暗反差。每个方向只统计图内有效相邻对。
- 相对反差取两值之差除以两值之和，分母在 GT 端至少为 0.04，在 Hue 输入端至少为 2/255。两个方向的 L1 取平均。日志中的 `prior_loss` 为未乘权重的均值。`--prior-weight` 默认 0.01，属于试验起点。若要严格控制额外监督变量，第一和第二批都加 `--prior-weight 0`，并使用独立输出目录。默认配置比较的是各先验连同其监督的效果。

## 评测、续训与单组实验

```bash
# 选定注入方式后，评测同一方式的四个先验，均读取各自 best.pt
bash "$RUN" eval real "$DATA" "$OUT" "hue_$METHOD" --lpips
bash "$RUN" eval real "$DATA" "$OUT" "stage2_$METHOD" --lpips

# 仅在对应组中断时使用，保持原训练参数
bash "$RUN" resume real "$DATA" "$OUT" hue_concat --lpips

# 只补跑一个未训练的组合
bash "$RUN" train real "$DATA" "$OUT" gray_replace --lpips
```

- 可直接指定任意 `{hue,gray,adapt,boundary}_{replace,concat,residual}`。两批默认各跑三组，全部 12 个组合都支持单跑。已存在的训练目录不会被覆盖。批次中断时，先续训中断组，再按组名单独启动尚未运行的组。
- `controls` 可选跑 `max_base`、`y_base`、`i2_base`，分别与 `bg_relation` 中的 `max_additive`、`y_additive`、`i2_additive` 使用同一模型定义。Y 和 I₂ 基线会切换完整色彩坐标。已有相同配置基线时无须重跑。这三项不计入六组。
- `real` 为全图 batch 1、1500 轮、LOLv2-Real 输出协议，沿用 VGG 重建配方。`v1` 为 crop 256、batch 8、1500 轮、GT-mean，评测优先读 `eval15`。`syn` 为全图 batch 1、500 轮。默认每 10 轮验证。首次使用 VGG 或 LPIPS 可能需要下载对应的公开权重。
- `BG_PYTHON` 指定 Python，`BG_TRAIN`、`BG_VAL`、`BG_TEST` 覆盖路径。每组写入 `OUT/数据集/seed_种子/bg_light_prior/组名/`，包括 `config.json`、`metrics.jsonl`、`best.pt` 和 `latest.pt`。
- 快速检查命令可用独立输出目录，在训练命令后追加 `--epochs 1 --eval-every 1 --perceptual-weight 0 --l1-weight 1 --workers 0`，去掉 `--lpips` 可避免下载评测权重。此配置只用于验证流程。
- 模型和命令行测试在仓库根目录运行 `OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test*bg_light*.py' -v`。
