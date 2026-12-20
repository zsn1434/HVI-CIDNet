# HVI 二次亮度训练

在含有 `experiments/runner.py`、`experiments/ay.py` 的 HVI-CIDNet 仓库根目录运行。下载补丁包的用户只需要把其中的 `experiments` 和 `tests` 合入仓库。复用原有训练环境。首次推荐 `fixed --terms 9`。主干为原 CIDNet，保留 LCA，不加载 BG 双观测、粗细头、Beta Predictor 或 CMIG-Net。

## 先检查九个参数

每个划分应包含 `Low/Normal` 或 `low/high`。若只有 Train 和 Test，先从 Train 中按场景留出独立 Val，并从 Train 中移除对应样本。校准和训练都只用剩余 Train。请勿将 Test 用于挑选轮次、超参数或拟合亮度。

```bash
DATA=./datasets/LOLv2/Real_captured
OPENBLAS_NUM_THREADS=1 python -m experiments.hvi_quadratic calibrate \
  --train-dir "$DATA/Train" > quadratic_calibration.json
```

这一步可选。只使用 CPU，逐对统计原图，不训练网络。训练 fixed 或 tune 时会自动根据本次的训练目录重做校准。输出包括以下内容。

- `theta` 按 a、b、c、a²、b²、c²、ab、bc、ac 排列，未选中的系数补零。
- `bootstrap_std` 和 `bootstrap_95` 来自按图像有放回抽样 200 次，后者为第 2.5 和 97.5 百分位数。区间跨零时，优先检查该项是否有稳定贡献。
- `leave_one_out.mse` 每次留出一张训练图，用其他图重新拟合并在留出的图上测量。比较 max、3、6、9 项的 8×8 块内对数增益均方误差，越低越好。它衡量同一块共用一个增益的近似难度，不能替代恢复网络的 PSNR、SSIM 和 LPIPS。仅有一张有效图时没有留一结果。

## 训练

以下沿用此前 LOLv2-Real 整图、batch 1、1500 轮的对照设置。训练需要项目原有 VGG 感知损失权重。可先只运行 fixed9，确认验证曲线正常再跑其余组。每组使用独立输出目录，同一随机种子和相同数据划分。

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/hvi_quadratic
SEED=1140625143
run_quadratic_real() {
  local name="$1"
  shift
  python -m experiments.hvi_quadratic train \
    --train-dir "$DATA/Train" --val-dir "$DATA/Val" \
    --out "$OUT/$name/seed_$SEED" --seed "$SEED" \
    --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
    --perceptual-weight 0.01 --eval-protocol lolv2-real "$@"
}
run_quadratic_real fixed9 --coordinate fixed --terms 9
```

在同一个 Bash 会话中运行对照。优先固定 9 项与 max，再对比固定 6 项和微调。训练完成后用另两颗配对随机种子复核。若已有原始 CIDNet 裸权重，可对所有实验统一加上 `--init /path/to/baseline.pth`。主实验推荐统一从头训练，以免预训练权重偏向 MaxRGB。

```bash
run_quadratic_real max      --coordinate max
run_quadratic_real fixed6   --coordinate fixed --terms 6
run_quadratic_real tune9    --coordinate tune --terms 9 --freeze-epochs 20 --tune-radius 0.05
run_quadratic_real scratch9 --coordinate scratch --terms 9
```

| 参数 | 作用 |
|---|---|
| max | 坐标固定为 MaxRGB，使用本入口的相同解码与监督 |
| fixed | 从 Train 的局部增益用岭回归闭式拟合，整个训练过程冻结这些系数 |
| tune | 同样初始化，前 20 轮冻结。之后用 θ=θ₀+0.05 tanh(δ) 更新，δ 从 0 开始，和主干共用 Adam |
| scratch | 系数从 0 开始，只通过恢复损失学习。初始亮度为 MaxRGB |
| --terms 3 / 6 / 9 | 依次保留一次项、再加三个平方项、再加三个交叉项。低阶组会重新拟合全部有效项 |

中断后原命令追加 `--resume`，例如 `run_quadratic_real tune9 --coordinate tune --terms 9 --freeze-epochs 20 --tune-radius 0.05 --resume`。沿用原始总轮数。继续训练或评测都从检查点恢复系数。每次验证前对应轮次的起始系数会打印在终端。输出目录包含 `config.json`、`metrics.jsonl`、`latest.pt` 和验证 PSNR 最高的 `best.pt`，校准组还会生成 `calibration.json`。

## 评测和复核

```bash
python -m experiments.hvi_quadratic eval \
  --checkpoint "$OUT/fixed9/seed_$SEED/best.pt" \
  --val-dir "$DATA/Test" --eval-protocol lolv2-real --lpips
python -m unittest discover -s tests -p 'test_hvi_quadratic.py' -v
```

LPIPS 需要另装项目的 lpips 依赖及 AlexNet 权重。先去掉 `--lpips` 可只测 PSNR、SSIM。切换到 LOLv1 或 Synthetic 时，使用该数据集的训练目录重新拟合，切换训练损失和评测协议，见仓库 `experiments/README.md`。不要将 Real 的系数当作跨数据集的通用常数。

## 公式与实现边界

记 M=max(R,G,B)，(a,b,c)=RGB/M−1，φ=(a,b,c,a²,b²,c²,ab,bc,ac)。亮度 J=M exp(θᵀφ)。黑色约定 J=0。每个训练图对构造 g=log(M_target/M_low) 和 A=φ_target−φ_low。在各自 8×8 块的有效像素上去均值，按图等权最小化 mean((Dg+DAθ)²)+λ‖θ‖²。λ 默认 1e−5。要求两图的 M 均在 [4,250] 灰阶内，每块至少保留两个有效点，末端不完整的块只使用真实像素。没有任何可用块时停止并报告原因。

网络正向用 J 调整 HVI 的色度半径，解码根据预测的色相与饱和度恢复峰值为 1 的方向 u，再计算 RGB=J u / exp(θᵀφ(u))。数值保护将指数因子限制在 [1/4,4]，解析拟合和留一指标按未截断公式计算。仅半径函数使用 [0,1] 内的亮度，解码允许 J>1，最后约束 RGB。没有强制通道单调性。该入口的 max 对照与其他组使用相同的稳定逆变换、固定 k=0.2 的参考 HVI 损失，不保证与其他入口的原始 CIDNet 浮点结果逐位一致。Real 测试使用内部 0.8 增益。所有模式保留相同的主干和监督口径。
