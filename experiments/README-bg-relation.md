# BG Relation · 低光输入与恢复初稿的局部关系

这个实验把两个问题拆开验证。第一，整图学一个 β 相比直接用固定亮度坐标有多少收益？第二，输入和恢复结果对局部明暗、色彩浓淡的判断出现分歧时，原始低光观测能否帮助校正？

所有组沿用 `bg_unified/i2_additive` 的主干、普通跳连、加性粗细校正和公共损失。保留 `I_LCA5` 的原有旁路，不引入双观测传播、经验库或预训练 Response 权重。原有 `bg_unified` 的入口和检查点保持独立。

## 先跑主实验

在仓库根目录使用原 BG 的 Python 环境。路径按实际数据位置修改。训练集、验证集和测试集各自包含 `Low/Normal` 或 `low/high` 两个配对目录。若只有 Train 和 Test，请先从 Train 留出独立验证集，训练目录排除留出的样本。避免在 Test 上挑最佳轮次。

```bash
RUN=experiments/run_bg_relation.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/relation
export BG_SEED=1140625143

bash "$RUN" train real "$DATA" "$OUT" main --lpips
bash "$RUN" eval  real "$DATA" "$OUT" main --lpips
```

`main` 从零开始顺序跑三组。算力允许时，可**直接将 main 换成 factorial**，多跑细校正单独启用的一组。若已有 main 的结果，只需补跑 `i2_fine`。组间不加载彼此的权重。

| 组名 | 原有粗细校正 | 新增明暗关系 | 新增饱和度关系 |
|---|:---:|:---:|:---:|
| `i2_additive` | ✓ | | |
| `i2_coarse` | ✓ | ✓ | |
| `i2_fine` | ✓ | | ✓ |
| `i2_joint` | ✓ | ✓ | ✓ |

四组都固定使用二阶加权亮度 I₂。`coarse` 和 `fine` 指新增关系分支的位置，四组原有的粗头和细头都在。新增分支末层零初始化。同一种子下，四组初始输出与旧版 `i2_additive` 一致。联合组增加 154 个参数。

## 分开检验亮度坐标和局部先验

可将命令中的 `main` 换成一个组名或下列集合。`all` 会串行跑全部 13 个唯一组。不同集合有重叠，若输出目录已有结果，训练器会拒绝覆盖。补跑时逐个指定缺少的组，或换一个输出根目录。

| 集合 | 组名 | 对照目的 |
|---|---|---|
| `brightness` | `max_additive`、`y_additive`、`i2_additive`、`shared_y_additive`、`adaptive_y_additive` | 固定坐标、数据集共享 β、逐图 β |
| `prior` | `y_additive`、`ring_y_additive`、`smooth_y_additive`、`ring_ay_additive` | 检验环带信息、普通平滑和改变完整坐标的区别 |
| `y` | `y_additive`、`y_coarse`、`y_joint` | 将主实验的 I₂ 换为普通加权亮度 Y |

**亮度坐标。** M 为 MaxRGB，Y 为 0.299R + 0.587G + 0.114B，I₂ 为对三个通道平方做同样加权后开方。共享和逐图版都采用 `I = (1 − β)M + βY`，初始 β 约 0.119。共享版只有一个可学习标量，逐图版沿用 AY 的 64×64 整图缩略图预测器，训练裁剪时保留整图上下文。完整坐标改变时，HV 半径和解码使用相同的亮度定义。MaxRGB 组仍使用本实验的公共主干、粗细校正和可微解码。

**环带对照。** 每个 2×2 中心块取加权亮度均值 y，周围 6×6 去掉中心后取均值 r，边缘仅计算图内邻居。令 d 为块内 M − Y 的均值。在归一化 RGB 上，用 `α = clip((r − y)d / (d² + (1/255)²), 0, 1)` 判断向 M 移动能否靠近周围亮度。它只用低光输入，没有可学习参数。这个局部平滑假设可能在物体边缘失效，所以保留直接平滑对照。

- `ring_y_additive` 只把 I 编码器输入改为 `Y + α(M − Y)`。原始 HVI、残差基准和解码保持 Y。
- `smooth_y_additive` 仅把同一位置改成 `(Y + r)/2`，检验是否仅靠平滑就能获得收益。
- `ring_ay_additive` 在整套 HVI 编码、粗细校正和解码中采用 `β = 1 − α`。这和 AY 的插值公式等价，改变的是系数来源与空间范围。

## 关系分支如何工作

两个分支都比较相距 8 个原图像素的水平、垂直 2×2 块对。扫描整张半分辨率网格，不跨图像边缘。仅当低光中心差异足够大、低光环带支持相同排序、当前恢复结果给出相反排序时，新增分支才为这对位置投票。其余位置保留主干和原有校正，邻近有效投票仍可通过上采样影响这些位置。

- **明暗关系**比较输入 Y 和主干初稿解码后的 Y，低光差异门槛为 1/255。小网络读取中心差、环带差、初稿差和两端平均亮度，决定支持哪种排序。两端获得符号相反的增量，写入半分辨率粗头的 I 残差。原有上采样保持每个 2×2 区域的平均增量。
- **颜色关系**比较输入与粗校正结果的饱和度 S，低光差异门槛为 0.05。额外输入两侧阶段的相对峰值偏差 `(M−Y)/M`、亮度及 HV 方向一致程度。新增分支沿粗结果的 HV 方向调整半径，限制向内的步长，避免穿过原点。原有细头仍可修正 H、V。细阶段不直接改变 I，最终 RGB 限幅后亮度仍可能变化。

这里的分歧只提供候选位置。模型可以支持原图、支持当前预测或不给增量。两条分支各用一个两层 1×1 卷积网络，水平和垂直共用参数。测量时停止对观测量反传，网络参数通过最终重建损失学习。中间 RGB 解码不应用数据集的输出增益。

**可选监督。** 默认 `--order-weight 0`，先检验结构本身。要单独评估 GT 排序监督，用不同输出根目录运行以下命令。

```bash
bash "$RUN" train real "$DATA" ./results/relation_order i2_joint --order-weight 0.01 --lpips
```

训练中仅对上述冲突对计算额外二分类损失。GT 的 Y 差异至少 4/255 或饱和度差异至少 0.05 时，按对应分支判断 GT 排序是否支持低光输入。每条分支分别对有效对取均值，空集为零。0.01 为试验值。所有模型推理只接收低光图，LOLv1 的 GT-mean 仅在指标计算时用参考图。

## 路径、续训与日志

默认训练、验证和评测分别读取 `$DATA/Train`、`$DATA/Val`、`$DATA/Test`。LOLv1 评测优先读取 `$DATA/eval15`。可用 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 覆盖，`BG_PYTHON` 指定 Python。支持 `real`、`v1`、`syn`。

```bash
# 仅恢复已启动的组。保留原训练参数、数据目录和随机种子。
bash "$RUN" resume real "$DATA" "$OUT" i2_joint --lpips
# 第二颗种子
BG_SEED=2009891128 bash "$RUN" train real "$DATA" "$OUT" main --lpips
# 指定既有的数据划分
BG_TRAIN=/data/LOLv1/train_subset BG_VAL=/data/LOLv1/heldout bash "$RUN" train v1 /data/LOLv1 "$OUT" i2_joint --lpips
bash "$RUN" train syn /data/LOLv2/Synthetic "$OUT" main --lpips
```

| 数据集 | 轮数 | 裁剪 / batch | 评测 |
|---|---:|---|---|
| `real` | 1500 | 整图 / 1 | lolv2-real，最终输出增益 0.8 |
| `v1` | 1500 | 256 / 8 | lolv1，GT-mean |
| `syn` | 500 | 整图 / 1 | plain |

学习率 1e-4，默认每 10 轮和最后一轮验证。沿用公共训练器的 RGB 和固定参考 HVI 损失。Real 默认使用 VGG19 感知损失，v1 和 syn 另有 L1、SSIM 与边缘损失。VGG19 和可选的 AlexNet LPIPS 需要对应预训练权重。仅做离线流程验证时，使用新输出目录、去掉 `--lpips`，追加 `--epochs 1 --perceptual-weight 0 --l1-weight 1`。该配置改变训练目标。

每组写入 `$OUT/数据集/seed_种子/bg_relation/组名/`。`latest.pt` 用于续训，`best.pt` 按验证 PSNR 保存。`metrics.jsonl` 中的下列量是训练期间的统计。

- `beta_mean`、`beta_std`、`beta_ge_0999` 分别记录 β 均值、标准差与接近 1 的比例。逐图和共享版按样本统计，环带完整版按像素统计。
- `exposure_coverage`、`color_coverage` 为有效冲突对占所有合法位置对的比例。`*_trust` 为冲突对上支持输入排序的平均 sigmoid 分数。0.5 对应中性，空集记为 null。这些分数不代表判断准确率。

训练时权重在变化，训练日志里的 β 标准差也包含优化过程产生的变化。检查逐图自适应时，使用同一个最佳检查点评测。`--diagnostics` 在标准输出逐图打印 JSON，再输出全数据集汇总。逐图版查看汇总行的 `beta_std`，单张图只有一个 β 时行内标准差必然为零。环带版按补齐到 8 的倍数后的网格统计。

```bash
bash "$RUN" eval real "$DATA" "$OUT" adaptive_y_additive --diagnostics | tee beta_eval.log
```

建议保持相同划分、训练轮数、验证频率和种子，分别比较各组在独立测试集的 PSNR、SSIM 与 LPIPS。单个最佳轮次无法证明自适应有效。

```bash
python -m unittest discover -s tests -p 'test*bg_relation*.py'
```
