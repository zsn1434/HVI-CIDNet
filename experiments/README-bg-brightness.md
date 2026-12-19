# BG 自适应亮度消融

实验入口为 `python -m experiments.bg_brightness`。所有亮度消融使用同一套 `bg_exposure_symmetric` 主干、互补观测、粗细校正头和训练损失。现有 CIDNet、BG 和 BG Exposure 的入口继续使用各自的训练命令。比较亮度公式时，以同一主干的线性亮度组为归因基线。

在所选亮度坐标上研究互补观测、区域曝光和局部细节的分工时，可使用独立的 `bg_coarse_fine` 入口。[粗细校正实验](README-bg-coarse-fine.md)

令 $M=\max(R,G,B)$，$Y=0.299R+0.587G+0.114B$，$I_r=(0.299R^r+0.587G^r+0.114B^r)^{1/r}$。算术组使用 $I=(1-\beta)M+\beta I_r$，几何组使用 $I=M^{1-\beta}I_r^\beta$。每次训练固定通道权重和 $r$，默认逐图预测一个 $\beta$。

| 组名 | 插值 | `--intensity-order` | β 设置 |
|---|---|---:|---|
| `linear_y` | `arithmetic` | 1 | 逐图预测，复现同主干现有亮度公式 |
| `geometric_y` | `geometric` | 1 | 逐图预测 |
| `linear_r2` | `arithmetic` | 2 | 逐图预测 |
| `geometric_r2` | `geometric` | 2 | 逐图预测 |
| `geometric_r4` | `geometric` | 4 | 逐图预测 |
| `luma` | `arithmetic` | 1 | `--beta-mode fixed --fixed-beta 1`，直接取 $Y$ |

前四组构成 $2\times2$ 对照。固定 $r$ 比较插值方式，固定插值方式比较一阶和二阶。几何组支持补跑 $r=0.5,3$，结合 $r=1,2,4$ 检查阶数的影响。用同主干原版 HVI 作为参照时，可继续使用 `python -m experiments.bg_exposure_symmetric train` 并加上 `--ablation no_beta`，完整训练命令见[共享传播实验](README-bg-exposure-symmetric.md)。

已有 `linear_y` 结果且训练预算、种子、数据划分和选权重规则相同时，可跳过该组。此前直接在 Test 上挑最高 PSNR 的结果使用了不同的选权重规则，适合单独记录。

亮度坐标统一用于正向 HVI、双观测、方向证据和辅助亮度监督。HVI 的色相、饱和度计算和基于亮度的色度半径保持原有规则，半径的亮度输入随方案改变。解码时，先恢复峰值为 1 的 RGB 方向 $u$，再用 $I\,u/I(u)$ 恢复 RGB 幅值。RGB/HVI 重建损失仍在原有参考坐标中计算。

## LOLv2-Real 训练和评测

使用项目现有 PyTorch 环境，在仓库根目录运行。`Train`、`Val`、`Test` 各自包含 `Low/Normal` 或 `low/high` 配对目录。若只有 Train/Test，从 Train 固定留出 Val，所有组共用同一划分。训练按 Val PSNR 保存 `best.pt`，最终用 Test 评测。下例沿用此前全图、batch 1 设置并使用三颗配对种子。改用裁剪时，所有组同步调整 `--crop` 和 `--batch-size`。

```bash
set -eo pipefail
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/bg_brightness
ENTRY=experiments.bg_brightness

run_group() {
  local name=$1
  shift
  local seed
  for seed in 42 1140625143 2009891128; do
    python -m "$ENTRY" train --train-dir "$DATA/Train" --val-dir "$DATA/Val" \
      --out "$OUT/$name/seed_$seed" --seed "$seed" \
      --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
      --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
      --eval-protocol lolv2-real "$@"
    python -m "$ENTRY" eval --checkpoint "$OUT/$name/seed_$seed/best.pt" \
      --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips \
      | tee "$OUT/$name/seed_$seed/test_metrics.log"
  done
}

run_group linear_y     --interpolation arithmetic --intensity-order 1
run_group geometric_y  --interpolation geometric  --intensity-order 1
run_group linear_r2    --interpolation arithmetic --intensity-order 2
run_group geometric_r2 --interpolation geometric --intensity-order 2
run_group geometric_r4 --interpolation geometric --intensity-order 4
run_group luma         --interpolation arithmetic --intensity-order 1 --beta-mode fixed --fixed-beta 1

# 补充幂指数扫描时运行这两组。
# run_group geometric_rhalf --intensity-order 0.5
# run_group geometric_r3    --intensity-order 3
```

每组评测日志末行是 PSNR、SSIM、LPIPS 的 JSON 记录。按配对种子汇总均值和标准差，也可报告同种子差值。中断后用原训练命令追加 `--resume`，配置和原定总轮数保持一致。评测自动读取 checkpoint 中的亮度配置，评测协议仍通过命令行指定。Real 的 `lolv2-real` 使用内部 0.8 增益，默认关闭 GT-mean。LOLv1 和 Synthetic 可替换数据路径和 `--eval-protocol`，分别使用 `lolv1` 和 `plain`。LOLv1 若使用 `--gt-mean`，应给所有参评组使用相同设置并单独注明。

从已有对称 BG 初始化时，给训练命令加入 `--init-bg-exposure-symmetric /path/to/best.pt`。比较同一批消融时，各组使用同一初始化方案。

## β 的逐图预测对照

在 Val 上选定 $r$ 后，对照固定 β、学习一个全局 β，以及学习逐图 β。以下用 $r=2$ 示范，可和上面的 `geometric_r2` 直接配对。

```bash
for value in 0.25 0.50 0.75; do
  run_group "geometric_r2_fixed_$value" --intensity-order 2 --beta-mode fixed --fixed-beta "$value"
done
run_group geometric_r2_shared --intensity-order 2 --beta-mode shared

for seed in 42 1140625143 2009891128; do
  python -m experiments.bg_brightness eval \
    --checkpoint "$OUT/geometric_r2/seed_$seed/best.pt" \
    --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips --shuffle-beta --seed 42 \
    | tee "$OUT/geometric_r2/seed_$seed/test_shuffle_beta.log"
done
```

`--shuffle-beta` 将同一批评测图的 β 按固定种子循环错配，保留原有预测分布且每张图都收到另一张图的 β。用它与同权重、同协议的正常推理比较即可，无需重新训练。评测集至少有两张图。

## 亮度、色差与跨分支响应

```bash
python -m experiments.bg_brightness_analysis \
  --checkpoint "$OUT/geometric_r2/seed_42/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real \
  --out "$OUT/geometric_r2/seed_42/analysis.json"
```

对其他公式使用相同输入重跑。报告按低光输入的饱和度和红、绿、蓝色相分组，记录输出亮度 MAE、亮度梯度 MAE、CIE Lab ΔE76、输入亮度坐标相对 MaxRGB 的变化及各组像素数量。报告也包含逐图 β、与输入平均亮度和饱和度的 Pearson 相关系数，以及编码器第二级 LCA 两个方向的跨分支残差 RMS 与查询 RMS 的比值。该比值用于描述模块响应，要判断逐图 β 是否改善恢复质量，可结合正常推理与 `--shuffle-beta` 的误差变化。此分析使用浮点输出计算误差，主指标使用训练器的 8-bit 评测口径。
