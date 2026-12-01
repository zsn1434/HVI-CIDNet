# BE · AY 亮度坐标下的降采样与 I/HV 主干交互

BE 将 AY 的逐图亮度坐标用于两个编码尺度和两个解码尺度。默认模型有 **2,430,602** 个参数，比 AY 的 **2,275,832** 多 **154,770**（约 **6.8%**），低于 TPCNet Real 的 **2,617,563**。使用 `sum(p.numel() for p in model.parameters())` 统计，包含为消融保留的层。训练入口在 [be.py](be.py)。

## 三处改动

1. **逐图可逆亮度坐标。** 沿用 AY。每张低光图的 64×64 缩略图预测一个 β，亮度为 `Lβ(x) = (1−β)·maxRGB(x) + β·luma(x)`，其中 `luma` 使用 Rec.601 权重。训练裁剪共享整图的 β。输入 HVI、两级降采样、两级 I/HV 交互和最终 RGB 逆变换共用该 β。[AY](ay.py)
2. **在降采样时显式保留颜色混合带来的亮度差。** I/HV 两路的全尺寸 → 1/2、1/2 → 1/4 降采样均改成先对特征做 2×2 均值池化，再卷积融合原图统计。I 路看到池化 RGB 的 `Lβ`、当前一级的亮度差和从全尺寸累计的亮度差。每一级的局部差为 `mean(Lβ(x)) − Lβ(mean(x))`，其值等于 `(1−β)·[mean(maxRGB(x)) − maxRGB(mean(x))]`。HV 路再读入池化 RGB 及四个采样位置相对块均值的 RGB 偏差。这样，降采样后的特征仍可利用块内的颜色结构。公式针对输入 RGB 的均值池化，可用验证集检验该统计量与模型误差的关系。
3. **在主干内拆出色度更新附带的亮度变化。** 1/4、1/2 解码尺度改用显式 I/HV 交互。设当前 RGB 状态为 `x`，HV 提议三通道更新 `d`。解析拆分计算 `t = Lβ(x+d) − Lβ(x)`，把 `d−t` 用作色度更新，把标量 `t` 传给 I 路。这里标量从 RGB 三个通道中同时减去，因此 `Lβ(x+d−t) = Lβ(x)`，包括最大通道变化的情况。I 路读取第②步的亮度统计和当前状态，决定接收多少 `t`，并预测额外的曝光修正。中间 RGB 越界时，沿着指向同亮度灰色的方向缩小色度幅度。粗尺度的 RGB 修正继续传给半分辨率交互，两路更新后的特征送往下一解码层。末端仍使用 AF-wide 的粗细残差头和 AY 的 RGB 逆变换。

## 开始训练

从仓库根目录打开 Bash。将 `REAL` 设为自己的 LOLv2-Real 路径。`Train`、`Val`、`Test` 每个划分内提供成对的 `Low/Normal` 或 `low/high`。如果只有官方 Train 和 Test，可固定从 Train 留出 Val。同组实验使用相同的数据划分、训练轮次、种子和初始化方式。

```bash
REAL=./datasets/LOLv2/Real_captured

train_real() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "results/real_be/$tag" \
    --crop 400 --batch-size 8 --eval-protocol lolv2-real \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --epochs 1500 --eval-every 10 --lr 0.0001 --seed 42 "$@"
}

train_real be full
```

Real 训练沿用 AY 的 RGB 与固定 HVI 双域目标，两个域的 L1、SSIM 和边缘项均为 0。验证和测试使用 `lolv2-real` 的内部 α=0.8，关闭 GT-Mean。若使用 AF-wide 热启动，在独立输出目录运行 `train_real be from_af --init-af-wide results/real/af_wide/best.pt`。继续该次训练时，运行 `train_real be from_af --resume`，并带上初次训练设置的消融参数。`best.pt` 由 Val PSNR 选择，`latest.pt` 用于续训。

```bash
python -m experiments.be eval --checkpoint results/real_be/full/best.pt \
  --val-dir "$REAL/Test" --eval-protocol lolv2-real --lpips
```

评测时从 checkpoint 恢复模型和消融开关，数据集协议在命令里指定。LOLv1 用 `crop256 / batch 8`、`lolv1 --gt-mean`，Syn 用 `crop0 / batch 1`、`plain`。两者训练使用 `L1=1, D=0.5, E=50, HVI=1, P=0.01`。[三个数据集的完整命令](README.md#当前-lol-训练与评测配置)

## 消融

| 训练命令 | 检验内容 |
|---|---|
| `train_real ay ay` | AY 对照 |
| `train_real be downsample --exchange legacy` | ①＋②，使用 AY 的解码交互 |
| `train_real be exchange --downsample legacy` | ①＋③，交互从均值池化的低光 RGB 获取同尺度状态，亮度差提示置零 |
| `train_real be full` | ①＋②＋③ |
| `train_real be no_gap --no-gap-feedback` | 编码器继续使用亮度差，只在解码交互中关闭亮度差提示，检验②到③的直接连接 |
| `train_real be learned --exchange learned` | 通过可学习的 3→1 线性投影估计 `t`，保留两个解码块和 RGB 状态传递 |
| `train_real ay ay_max --beta-mode max` | AY 架构使用固定 `maxRGB`，作为固定坐标对照 |
| `train_real be full_max --beta-mode max` | 完整结构使用固定 `maxRGB`，用来检验逐图 β 与主干改动的交互 |

也可在 BE 类内部用 `--downsample legacy --exchange legacy` 复现 AY 的计算路径。固定坐标消融中，`--beta-mode shared` 可用来对照全数据共享 β 与逐图 β。报告 PSNR、SSIM、LPIPS 时使用同一验证选模规则、同一评测协议。当前验证包括数值测试与小样本 CPU 训练和评测，正式 LOL 指标待完整训练。
