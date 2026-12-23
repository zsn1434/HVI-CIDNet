# BG Local 等权亮度与五层动态调制

从仓库根目录运行。默认只训练 E1 和 E2。保留原始 [BG Local joint](README-bg-local.md) 的 β 预测器、粗细校正、损失函数和跳跃连接。所有组都保留 `I_LCA5` 旁路。

| 本轮组别 | 模块 | 二阶亮度 | 调制 | 参数量 |
| --- | --- | --- | --- | ---: |
| E0 对照 | `experiments.bg_local` | 原加权 | 关闭 | 2,287,146 |
| E1 RMS | `experiments.bg_local_rms` | 等权 | 关闭 | 2,287,146 |
| E2 Dynamic | `experiments.bg_local_dynamic` | 原加权 | 五层 | 2,299,494 |
| E3 组合 | `experiments.bg_local_dynamic --equal-weights` | 等权 | 五层 | 2,299,494 |

## 快速开始

以下命令从 LOLv2-Real 的 Train 中按参考图分组留出 30 组做验证。已有独立 Val 时，去掉 `--holdout 30`。启动器依次在单卡上运行各组，在验证集按 PSNR 选轮次，最后用 `eval` 读取 Test。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_dynamic
python -m experiments.run_bg_dynamic train real "$DATA" "$OUT" --holdout 30 -- --lpips
python -m experiments.run_bg_dynamic summary real "$DATA" "$OUT"
python -m experiments.run_bg_dynamic eval real "$DATA" "$OUT" -- --lpips
```

环境沿用 BG Local。首次运行感知损失和 LPIPS 时需准备相应的 VGG19 和 AlexNet 权重。可省略 `-- --lpips` 只记录 PSNR、SSIM。每个数据子目录使用 `Low/Normal` 或 `low/high` 配对。支持通过环境变量 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 指定实际路径。

| 数据集参数 | 默认目录 | 训练设置 | 评测 |
| --- | --- | --- | --- |
| `real` | Train / Val / Test | 全图，batch 1，1500 轮 | LOLv2-Real，内部增益 0.8 |
| `syn` | Train / Val / Test | 全图，batch 1，500 轮 | plain |
| `v1` | our485 / Val / eval15，也支持 Train / Val / Test | 裁剪 256，batch 8，1500 轮 | LOLv1，启用 GT-mean |

如需同时比较原版、两项独立改动和组合效果，使用新的输出目录。同一数据集下各组复用相同留出集。默认种子为 `1140625143`，可用 `--seeds` 覆盖。把 `--dry-run` 放在分隔符 `--` 前可预览命令。

```bash
OUT=./results/bg_dynamic_all
python -m experiments.run_bg_dynamic train real "$DATA" "$OUT" --holdout 30 \
  --schemes e0 e1 e2 e3 --seeds 1140625143 2009891128 -- --lpips
python -m experiments.run_bg_dynamic summary real "$DATA" "$OUT" \
  --schemes e0 e1 e2 e3 --seeds 1140625143 2009891128
python -m experiments.run_bg_dynamic eval real "$DATA" "$OUT" \
  --schemes e0 e1 e2 e3 --seeds 1140625143 2009891128 -- --lpips
```

结果在 `$OUT/real/<组别>/seed_<种子>/` 下。重跑原训练命令会从各组的 `latest.pt` 续训。修改实验配置时另用输出目录。验证集同轮指标见 `summary.csv`，测试结果见 `test.csv`，两者都位于 `$OUT/real/`。单跑一组时，训练、汇总和评测都指定同一个 `--schemes`。

## 两项改动

**E1 等权亮度**　逐图预测 β，在最大通道与等权均方根之间做几何插值。

$$
M = \max(R,G,B),\quad I_2=\sqrt{(R^2+G^2+B^2)/3},\quad I_\beta=M^{1-\beta}I_2^\beta .
$$

编码、逆变换的颜色方向归一化、局部校正的参考亮度，以及细校正使用的 $\log(I_2/M)$ 都遵循同一个坐标。黑像素按 $I_2/M=1$ 处理，输出亮度为零。固定 HVI 参考损失和评测协议保持原样。要单测纯 RMS，在 E1 训练命令的 `--` 后追加 `--beta-mode fixed --fixed-beta 1`。

**E2 动态调制**　从整图 64×64 缩略图提取一次 48 维特征 $z$，并复用它预测的 β。对每个尺度生成通道系数。在亮度 LCA 完成跨分支注意力和前馈更新后，按通道调整本层的更新量。

$$
g_C=\alpha\tanh(W_C[z;\beta]),\qquad
F_{out}=F_{LCA}+g_C\odot(F_{LCA}-F_{in}).
$$

三个无偏置投影均为零初始化，默认 $\alpha=0.1$。每张图的通道系数在空间上共享，初始输出与相同权重、相同亮度定义的无调制模型一致。36 通道对应 I_LCA1、6，72 通道对应 I_LCA2，144 通道对应 I_LCA3、4。同宽层使用同一组系数。I_LCA2 仅调节四分之一分辨率跳连，I_LCA6 仍向局部颜色系数头传递原始 CAB 消息。各层复用同一 β，保持正逆变换一致。

## 旧权重、条件消融与逐图检查

- 使用 BG Local 的 `best.pt` 初始化新模型时，在训练命令的 `--` 后添加 `--init-bg-local /path/to/best.pt`，适用于 E1、E2、E3。若包含 E0，可用 `--init /path/to/CIDNet.pth` 为各组加载同一份原始 CIDNet 权重。
- `--condition-mode joint` 为默认。使用 `beta` 或 `features` 可分别只给调制器提供 β 或 48 维特征，亮度坐标仍按原配置生成。`--modulation-strength` 范围为 0 至 1，设为 0 可关闭特征调制。这两个选项只下发到 E2 和 E3。
- 训练、验证阶段保持相同的学习率、轮次、数据划分与种子。比较 E1 与 E0 看等权亮度，比较 E2 与 E0、E3 与 E1 看动态调制。LOLv1 启用了 GT-mean，结果应单独标注。

```bash
python -m experiments.run_bg_dynamic train real "$DATA" ./results/bg_beta_only \
  --holdout 30 --schemes e2 -- --condition-mode beta --modulation-strength 0.1

python -m experiments.bg_local_analysis --checkpoint "$OUT/real/e2/seed_1140625143/best.pt" \
  --val-dir "$OUT/real/split/Val" --eval-protocol lolv2-real --out "$OUT/real/e2-analysis.json"
```

逐图检查命令示例使用启动器生成的验证集。已有独立 Val 时改用对应目录。输出 JSON 中的 `gain_36_abs`、`gain_72_abs` 和 `gain_144_abs` 表示各尺度调制系数的平均绝对值，用于核对实际更新幅度。每次诊断使用新的输出文件名。
