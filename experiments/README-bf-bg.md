# BF 与 BG · AY 主干的两个独立实验

两个版本都从 AY 和 AF-wide 出发。低光整图预测 β，训练裁剪共享该 β，输入和最终 RGB 逆变换共用逐图亮度坐标。两版使用相同训练器和固定 HVI 辅助监督。每版可以分别关闭编码端和解码端改动。

| 入口 | 主干改变 | 总参数 | 相对 AY |
|---|---|---:|---:|
| AY | 对照 | 2,275,832 | 0 |
| BF | 在局部亮度方向上编码四个空间位置的颜色细节，解码时向增强后的方向转换 | 2,479,640 | +203,808 |
| BG | 按两组邻域观测的一致边缘传播主干特征，再按观测分歧融合跳连 | 2,475,203 | +199,371 |

参数按完整模型实例统计，包含供消融切换的原有层。两版均低于 TPCNet Real 的 2,617,563。正式 LOL 指标待完整训练。[BF 源码](bf.py) · [BG 源码](bg.py)

## BF · 提亮前后，用哪一个方向表示颜色边缘

1. **AY 定义亮度。** 当最大通道唯一时，AY 亮度对 RGB 的局部导数为 `(1−β)·one_hot(argmax RGB) + β·[0.299,0.587,0.114]`。当主导通道发生变化，亮度方向也可能变化。BF 用温度 0.04 的 softmax 平滑 one-hot，定义局部特征坐标。AY 自身的编解码仍使用原公式。
2. **编码器分开保存亮度与色度细节。** 在 1/2 → 1/4 处，将四个半分辨率 RGB 样本分别减去块均值，用 Householder 反射对齐上述方向。每个位置得到一个沿亮度方向的系数和两个垂直方向系数。I 路接收前者，HV 路接收后者，与各自的四相位特征共同降采样。保留完整三系数可逆地还原这些输入细节。该可逆性指局部反射算子。
3. **解码器在当前方向上修细节。** 解码器由两路深层特征生成粗颜色估计，重算局部方向，将保存的系数经原 RGB 空间转换到新坐标。在新坐标里学习四个位置的零均值修正，再将 RGB 细节和亮度方向分量写入对应跳连。以此检验增强前、后使用各自的局部方向是否有益。粗颜色估计由最终增强损失间接学习。

ExpoMotion（ECCV 2026）的多曝光融合与 Householder 投影提供了结构灵感。这里实现的是单图、由 AY 局部方向定义的反射及跨尺度坐标转换。此前 AV 和 BC 分解的是空间方向频带，BF 在 RGB 颜色维度上分解。旧配置下 AV 的 Syn PSNR 为 25.888，AF-wide 为 25.486，这组数据支持继续研究细节跳连。BF 是否进一步改善需独立测量。[ExpoMotion 论文入口](https://eccv.ecva.net/virtual/2026/poster/5176)

**可以先看的观测。** 在 Real Val 的 AY 输出上，对低光与预测的对应块分别求局部方向，按两方向夹角分组，在相近输入亮度与边缘强度下比较最终 RGB MSE。排除近灰色且最大通道近似打平的块，单列报告覆盖率。若较大夹角组误差较高，检查 BF 的收益是否也集中在这组，并与冻结原方向的 BF 比较。预测会影响分组，所有版本用同一份 AY 预测固定分组。

## BG · 暗处一条边缘是否有两组像素同时支持

1. **在 AY 坐标下构造互补观测。** 每个 2×2 RGB 块分成两条不相交的对角线，各自取均值。每条观测表示为 `(Lβ, R−G, B−G)`。两者的逐通道差提供局部不一致程度。细纹、错位和噪声均可能使差值升高。
2. **让有共同证据的边界阻断特征传播。** 在 1/4 编码层，分别计算两份观测的水平和垂直差分。对同号差分取较小幅度作为共同边缘证据，证据越强跨边传播越弱。I/HV 联合投影的 80 通道特征按该规则传播两步，传播引起的特征变化同时进入两路深层及编码跳连。每一步保留常量场，四邻域的单边更新系数至多为 0.24。
3. **用粗尺度结果重建半分辨率跳连。** 解码器由深层特征先预测两路半分辨率特征，然后融合原跳连与该预测。每通道的保留权重同时看原始两组观测的均值、分歧程度及两路预测误差幅值。这样，编码时的边缘传播改变解码先验，解码时仍可从原图回收细节。

NGPS（ECCV 2026）的结构保留与邻域采样，以及 Neighbor2Neighbor 的子采样观测，为这条路线提供问题背景。BG 采用固定互补对角观测、显式空间传播和有监督的跳连融合。旧 AD 将互斥采样用于训练期辅助任务，BG 在推理期也使用两组观测。旧 R 的 Real 为 24.02 / 0.8691，支持在相同协议下继续检验区域差异对亮度和颜色特征交互的作用。[NGPS 论文入口](https://eccv.ecva.net/virtual/2026/poster/4200) · [Neighbor2Neighbor，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Huang_Neighbor2Neighbor_Self-Supervised_Denoising_From_Single_Noisy_Images_CVPR_2021_paper.html)

**可以先看的观测。** 在相同 Real Val 图像上，用低光图和冻结 AY 的 β 分组。分别检查暗平坦区与细纹区的对角观测分歧。在每组比较 AY、BG 和关闭跳连分歧提示的 BG 的 RGB MSE，并查看高分歧细字、栅栏是否被抹平。若收益只来自平滑，可结合细纹组误差和整图 LPIPS 判断代价。

## 如何训练与比较

从仓库根目录运行以下 Bash 命令。REAL 指向含 Train、Val、Test 的目录，每个划分含配对的 Low/Normal 或 low/high。三个入口使用相同训练预算、划分和初始化方式。Real 评测内部 α=0.8，关闭 GT-Mean。

```bash
REAL=./datasets/LOLv2/Real_captured

train_real() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "results/real_bf_bg/$tag" \
    --crop 400 --batch-size 8 --eval-protocol lolv2-real \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --epochs 1500 --eval-every 10 --lr 0.0001 --seed 42 "$@"
}

train_real ay ay
train_real bg bg
train_real bf bf
```

若有同配置 AY，可复用它作为对照。已有 AF-wide 权重时可在独立目录传入 `--init-af-wide path/to/best.pt` 热启动。断点续训用原输出目录、原超参数和 `--resume`。正式比较用验证集 PSNR 选出的同一个 checkpoint 在 Test 上测三项指标。

```bash
for model in bf bg
do
  python -m "experiments.$model" eval --checkpoint "results/real_bf_bg/$model/best.pt" \
    --val-dir "$REAL/Test" --eval-protocol lolv2-real --lpips
done
```

## 训练消融版本

| Bash 命令 | 检验内容 |
|---|---|
| `train_real bf bf_encoder --ay-decoder` | 正交细节编码与 AY 解码 |
| `train_real bf bf_decoder --ay-encoder` | AY 学习特征降采样与方向转换解码，解码器仍读取原图细节 |
| `train_real bf bf_fixed --frame fixed` | 使用固定 Rec.601 方向，仅改局部特征坐标 |
| `train_real bf bf_frozen --freeze-frame` | 解码时在输入方向上学习细节更新 |
| `train_real bg bg_encoder --ay-decoder` | 双观测传播与 AY 解码 |
| `train_real bg bg_decoder --ay-encoder` | AY 深层特征与双观测跳连融合 |
| `train_real bg bg_uniform --uniform-edges` | 两步等权传播，检验共同边缘的贡献 |
| `train_real bg bg_blind --blind-skip` | 只在解码门中遮掉两份观测的分歧，仍可读取原图均值和特征残差 |

任一入口加 `--ay-encoder --ay-decoder` 可恢复 AY 计算路径。用 `--beta-mode max`、`shared` 和默认的 `image` 区分固定坐标、全数据共享坐标与逐图坐标。LOLv1 使用 crop256 / batch 8 和 GT-Mean，Syn 使用整图 / batch 1 和 plain。将通用训练命令的 MODEL 改成 bf 或 bg 即可。[三个数据集的训练与评测配置](README.md#当前-lol-训练与评测配置)

## 原版 BG 的 LOLv2-Real 消融

从仓库根目录运行。数据根目录包含 `Train`、独立的 `Val` 及最终评测用的 `Test`，每个划分包含配对的 `Low/Normal` 或 `low/high`。默认训练使用 crop 400、batch 8、seed 42 和 1500 轮。三项重建损失权重为 0，RGB 和 HVI 两域各使用权重为 0.01 的 VGG 感知损失。验证和测试统一使用 `lolv2-real` 的内部增益 0.8，关闭 GT-Mean。

```bash
REAL=./datasets/LOLv2/Real_captured
OUT=./results/lolv2_real_bg_ablation
bash experiments/run_bg_real_ablation.sh train "$REAL" "$OUT"
bash experiments/run_bg_real_ablation.sh eval "$REAL" "$OUT"
```

默认运行下表的九组。命令末尾可指定任意组名。

| 组名 | 传给 `experiments.bg` 的额外参数 | 对照 |
|---|---|---|
| `full` | 默认 | 完整 BG |
| `ay_control` | `--ay-encoder --ay-decoder` | 两处 BG 模块均关闭，使用 AY 前向路径 |
| `encoder_only` | `--ay-decoder` | 保留 BG 编码传播，使用 AY 跳连 |
| `decoder_only` | `--ay-encoder` | 使用 AY 编码，保留 BG 跳连融合 |
| `uniform_edges` | `--uniform-edges` | 保留两步传播，各条边等权 |
| `blind_skip` | `--blind-skip` | 跳连门控继续读取均值和特征差值，观测分歧设零 |
| `no_heads` | `--no-coarse-head --no-fine-head` | 直接使用 BG 主干残差 |
| `coarse_only` | `--no-fine-head` | 主干残差只经半分辨率粗头校正 |
| `fine_only` | `--no-coarse-head` | 全分辨率细头直接读取主干残差 |

例如，复用同配方下已有的 `full` 结果时，可只补训两个头的三个对照组。提前停止的组用 `resume` 恢复，保留同一目录和预算。

```bash
bash experiments/run_bg_real_ablation.sh train "$REAL" "$OUT" no_heads coarse_only fine_only
bash experiments/run_bg_real_ablation.sh resume "$REAL" "$OUT" fine_only
bash experiments/run_bg_real_ablation.sh eval "$REAL" "$OUT" full no_heads coarse_only fine_only
```

各组目录保存 `config.json`、`metrics.jsonl`、`latest.pt` 和按 Val PSNR 选出的 `best.pt`。测试从 checkpoint 恢复各组开关，输出 PSNR、SSIM 和 LPIPS。粗细头对照组都启用 BG 编码和解码，关闭的头跳过前向，其参数仍随 checkpoint 保存。同预算下比较 `coarse_only` 与 `no_heads`、`fine_only` 与 `no_heads`，再看 `full` 相对于两个单头组的增益。

如需消融亮度坐标，可将 `beta_shared` 和 `beta_max` 作为组名追加，分别使用全数据共享 β 和原版最大通道亮度。可通过环境变量 `BG_PYTHON`、`BG_EPOCHS`、`BG_EVAL_EVERY`、`BG_CROP`、`BG_BATCH_SIZE`、`BG_WORKERS` 和 `BG_SEED` 调整运行方式。`BG_INIT_AF_WIDE` 可让各组从同一个 AF-wide checkpoint 热启动。公平对比时，各组使用相同初始化、数据划分和训练预算。

## BG 的 SID 训练与黑图修复

AY 和 BG 共用的解码器现在给近灰像素使用固定色调，避免 `atan2` 反传时出现 NaN 或 Inf。这项修复自动生效。BG 还可以用 `--preclamp-i-weight` 在最终亮度截断前加入 Smooth L1 监督。目标亮度使用低光整图预测的 β 从长曝光 GT 计算。这条梯度在原始亮度低于零时仍然有效。该选项默认关闭。

将 SID 短曝光和对应长曝光整理为渲染后的 RGB 图。每个划分使用 `Low/Normal` 或 `low/high`，每对图使用相同文件名和尺寸。如果一个场景有多张短曝光，可以用不同的文件名重复保存对应的长曝光。先按场景划分 Train、Val、Test，再整理文件。

在仓库根目录运行。下面沿用 400 裁块和 batch 8，先用 L1 与截断前亮度监督验证训练稳定性。`--preclamp-i-weight 1` 是起点。用独立 Val 确认梯度有限、出图亮度和误差改善后，再确定完整训练的损失配方。

```bash
SID=./datasets/SID_paired
OUT=./results/sid/bg_preclamp

python -m experiments.bg train \
  --train-dir "$SID/Train" --val-dir "$SID/Val" --out "$OUT" \
  --crop 400 --batch-size 8 --epochs 1500 --eval-every 10 --lr 0.0001 \
  --l1-weight 1 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
  --perceptual-weight 0 --preclamp-i-weight 1 --eval-protocol plain

python -m experiments.bg eval \
  --checkpoint "$OUT/best.pt" --val-dir "$SID/Test" --eval-protocol plain --lpips
```

只验证色调修复时，使用原来的损失配置并省略 `--preclamp-i-weight`。改变损失时使用新的输出目录。`--resume` 要求与旧运行使用相同的训练配置，且 checkpoint 中的模型和优化器状态有限。新运行也可用原版 CIDNet 权重 `--init` 或 AF-wide 实验权重 `--init-af-wide` 初始化。SID 用 BG 自己的评测入口和 `plain` 协议。
