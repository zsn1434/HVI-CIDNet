# BG Unified · 二阶亮度与粗细色度校正

这里分别检验两个问题。用三个通道构造亮度，能否改善单用 MaxRGB 的恢复结果？粗校正改变亮度后，先按新亮度换算 HV，再学习颜色偏差，能否优于直接预测色度残差？

[模型实现](bg_unified.py) · [启动脚本](run_bg_unified.sh) · [测试](../tests/test_bg_unified.py)

## 实验分组

| 组名 | 输入和解码亮度坐标 | 区域亮度与色度粗校正 | 随亮度换算 HV | 全分辨率 HV 细校正 |
|---|---|---|---|---|
| `i2_only` | 加权 I₂ | 关 | 关 | 关 |
| `max_corrected` | MaxRGB | 开 | 开 | 开 |
| `unified` | 加权 I₂ | 开 | 开 | 开 |
| `max_only` | MaxRGB | 关 | 关 | 关 |
| `i2_additive` | 加权 I₂ | 开 | 关 | 开 |

`main` 顺序运行前三组，`all` 再加后两组。每组独立从零训练。校正组有 2,261,975 个注册参数，无校正组有 1,975,569 个。无校正组直接解码主干初稿，检查点中也没有粗头、细头或亮度适配器。

- **亮度坐标的收益**看 `unified` 对 `max_corrected`。两组的校正完全相同。“亮度不变”指保留 MaxRGB 定义，网络仍会提亮图像。无校正时再看 `i2_only` 对 `max_only`。
- **整套校正的收益**看 `unified` 对 `i2_only`，也可以用 `max_corrected` 对 `max_only` 复核。
- **随亮度换算 HV 的独立收益**看 `unified` 对 `i2_additive`。两组可学习参数相同，唯一开关是粗校正时的色度换算。仅凭前三组无法单独归因到这一步。

## 在仓库根目录运行

数据目录下放 `Train`、`Val`、`Test`，每个划分包含 `Low/Normal` 或 `low/high` 配对图像。若没有独立 Val，先从 Train 按场景划分固定的训练集和验证集。各组共用相同划分，按 Val 的 PSNR 选轮次。Test 仅用于最终评测。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_unified
RUN=experiments/run_bg_unified.sh
export BG_SEED=1140625143

# 三组主实验。若要一次跑五组，把 main 替换为 all
bash "$RUN" train real "$DATA" "$OUT" main --lpips

# 各自加载验证集最佳权重，在 Test 评测
bash "$RUN" eval real "$DATA" "$OUT" main --lpips
```

已跑完前三组时，按单组名补跑即可。每组结果保存到 `$OUT/<数据集>/seed_<种子>/<组名>/`，包括 `config.json`、`metrics.jsonl`、`best.pt` 和 `latest.pt`。

```bash
bash "$RUN" train real "$DATA" "$OUT" max_only --lpips
bash "$RUN" train real "$DATA" "$OUT" i2_additive --lpips
bash "$RUN" eval real "$DATA" "$OUT" all --lpips
```

单组中断后使用 `resume` 和原训练参数恢复，尚未开始的组继续用 `train`。已存在的实验目录不会被覆盖。切换种子时同步设置训练与评测的 `BG_SEED`。

```bash
bash "$RUN" resume real "$DATA" "$OUT" unified --lpips
BG_SEED=2009891128 bash "$RUN" train real "$DATA" "$OUT" main --lpips
```

支持用 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 单独指定划分路径，用 `BG_PYTHON` 指定 Python。可在命令末尾添加 `--eval-every 1` 等参数。比较最高分时保持验证间隔一致。以下两个数据集使用相同分组名。

```bash
bash "$RUN" train v1 ./datasets/LOLv1 "$OUT" main --lpips
bash "$RUN" train syn ./datasets/LOLv2/Synthetic "$OUT" main --lpips
```

| 数据集 | 默认轮数 | 输入 / batch | 验证和测试 |
|---|---:|---|---|
| `real` | 1500 | 整图 / 1 | lolv2-real，内部增益 0.8 |
| `v1` | 1500 | 256 裁剪 / 8 | lolv1 + GT-mean，测试优先使用 eval15 |
| `syn` | 500 | 整图 / 1 | plain |

学习率默认 1e-4，每 10 轮及最后一轮验证，所有组使用公共训练器的 RGB 与固定参考 HVI 重建损失。Real 仅用两域 VGG19 感知损失，v1 和 syn 同时使用 L1、SSIM 和边缘损失。没有额外的粗细分支监督。VGG19 与可选的 AlexNet LPIPS 需要预训练权重。若仅想在没有这些权重时验证流程，新建输出目录，去掉 `--lpips` 并追加 `--perceptual-weight 0 --l1-weight 1 --epochs 1`。此配置会改变训练目标。

也可以直接评测单个检查点。模型按保存的组名构建，若显式传入冲突的 `--group`，评测会报错。评测协议仍需按数据集指定。

```bash
python -m experiments.bg_unified eval \
  --checkpoint "$OUT/real/seed_$BG_SEED/unified/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips
```

## 实现细节

### 亮度坐标

固定二阶权重采用 $I_2=\sqrt{0.299R^2+0.587G^2+0.114B^2}$。所有组都不预测 β。I₂ 组保留原 HVI 的色相与饱和度，按新亮度重算色度半径。解码时同样用 I₂ 归一化 RGB 方向。MaxRGB 组用最大值归一化。两者共用 AY 的可微解码和固定参考 HVI 损失，`max_only` 是本实验的配对基线，不能直接等同于官方权重成绩。

### 粗校正

主干初稿记为 $(HV_0,I_0)$。沿用 BG Local 的半分辨率粗头与亮度适配器。上采样后修正每个 2×2 块的均值，使块内亮度增量的均值等于粗头预测，得到 $I_c$。

### 亮度变化对 HV 的影响

HVI 的色度半径含有亮度因子 $g(I)=(\sin(\pi I/2)+10^{-8})^k$。直接改变 I 而固定 HV，会改变解码饱和度。先构造保留初稿色相和饱和度的参考，再加预测的粗色度残差与细色度残差。

$$
HV_{ref}=HV_0\frac{g(I_c)}{g(I_0)},\qquad
HV_{out}=HV_{ref}+\Delta HV_c+\Delta HV_f.
$$

公式适用于未触发保护的像素。实现中两个半径的亮度输入限制在 [1/255, 1]，倍率上限为 4。初稿亮度在 0 到 1/255 之间时，按亮度线性减弱换算，非正初稿保留原 HV。该保护用于限制暗区放大。两个残差仍可改变颜色，RGB 限幅与评测门控也会影响最终颜色。`i2_additive` 直接取 $HV_{ref}=HV_0$。

### 细校正

细头读取输入 HVI 和粗校正后的总残差，只在原分辨率预测 H、V，最终 I 沿用 $I_c$。各组统一沿用普通双支路 LCA 与 I_LCA5 旁路，移除 Response 的 LCA2 额外权重、逐图 β 和旧版 2×2 亮度重分配。这样 MaxRGB 对照也不会间接读入旧版的 $\log(I_2/M)$。

```bash
python -m unittest discover -s tests -p 'test*unified.py' -v
```
