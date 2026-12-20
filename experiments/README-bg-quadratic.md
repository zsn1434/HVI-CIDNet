# 原版 BG 的九参数亮度对照

用 `experiments.bg` 对照 `experiments.bg_quadratic`，单独测量替换亮度坐标的收益。两组都使用[原版 BG](bg.py) 的编码传播、互补观测、跳连融合、LCA、粗细校正头及固定参考 HVI 损失。两组的共享参数按相同种子初始化。此实验不引入可学习曝光共享图，也不启用 BG Exposure、对称传播或 split_additive。

| 入口 | 亮度定义 | 参数量 |
|---|---|---:|
| `experiments.bg` | 默认逐图预测 β，混合最大通道和加权亮度 | 2,475,203 |
| `experiments.bg_quadratic` | 训练前标定九个全局系数，训练和测试时固定 | 2,460,466 |

新模型移除 β 预测器。九个系数以 `theta0` 缓冲区保存在检查点中，不计入可训练参数量。实验比较的是两套亮度策略的整体差异，包括是否逐图预测参数。

## LOLv2-Real 配对训练

在仓库根目录执行，使用现有项目环境及 VGG 感知损失权重。每个划分应包含配对的 `Low/Normal` 或 `low/high`。若只有 Train 和 Test，先从 Train 按场景固定留出 Val，并将留出的图像从 Train 移除。两组共用划分、初始化种子、损失和选轮规则。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/bg_quadratic_comparison
SEED=1140625143

train_bg_coordinate() {
  local model="$1"
  shift
  python -m "experiments.$model" train \
    --train-dir "$DATA/Train" --val-dir "$DATA/Val" \
    --out "$OUT/$model/seed_$SEED" --seed "$SEED" \
    --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
    --perceptual-weight 0.01 --eval-protocol lolv2-real "$@"
}

train_bg_coordinate bg_quadratic
train_bg_coordinate bg
```

若已有同设置的原版 BG 结果，可跳过最后一行。中断后在相同 Bash 会话中执行 `train_bg_coordinate bg_quadratic --resume`，恢复原定总轮数及配置。评测从检查点读取系数，不依赖训练集。要复核其它种子，修改 `SEED` 后将两组都重跑。

## 统一评测

按同一 Val 上的 PSNR 选择 `best.pt`，再用 Test 计算该轮的 PSNR、SSIM 和 LPIPS。Real 沿用内部增益 0.8，关闭 GT-mean。不要把直接在 Test 选轮的历史最高分与本实验做配对比较。

```bash
for model in bg_quadratic bg; do
  python -m "experiments.$model" eval \
    --checkpoint "$OUT/$model/seed_$SEED/best.pt" \
    --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips
done
```

若缺少 AlexNet 权重可去掉 `--lpips`。切换到其他数据集时，两组统一使用[各数据集评测协议](README.md#当前-lol-训练与评测配置)，九参数组在相应 Train 上重新标定。

## 实现与复核

- 亮度取 $J=M\exp(\theta^\top\phi)$，其中 $M=\max(R,G,B)$，$(a,b,c)=RGB/M-1$，$\phi=(a,b,c,a^2,b^2,c^2,ab,bc,ac)$。全黑像素令 $J=0$。使用[九参数标定](README-hvi-quadratic.md)的 8×8 块内去均值、按图等权和岭回归，默认 `--ridge 1e-5`。固定分块仅用于训练前的统计。
- 同一亮度定义用于输入编码、两组互补观测的亮度通道、RGB 逆变换和可选的 `--preclamp-i-weight` 目标。指数因子限于 [1/4, 4]。有效 RGB 对应的亮度可以超过 1，只有色度半径的输入限制在 [0, 1]，最终对 RGB 限幅。
- `calibration.json` 记录系数、重采样统计和留一误差。验证与续训恢复检查点中的系数。若要验证训练链路，可将两组改成 `--epochs 1 --eval-every 1 --l1-weight 1 --perceptual-weight 0`，使用单独输出目录。
- 原版 BG 的 `--ay-encoder`、`--ay-decoder`、`--uniform-edges`、`--blind-skip`、`--no-coarse-head` 和 `--no-fine-head` 均保留。九参数组不接受 `--beta-mode`。主实验保持这些开关默认值。

```bash
python -m unittest discover -s tests -p 'test_bg_quadratic.py' -v
```
