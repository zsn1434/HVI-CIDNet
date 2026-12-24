# BG Local Response 的全局与局部经验检索

没有 Response 权重时，请用[从零训练入口](README-bg-response-scratch.md)，可在同一训练进程中自动建立固定库或定期更新库。

先比较 **off 与 global**，两组都从同一个 `bg_local_response` 检查点继续训练。前者复现原模型，后者只改变逐图 β。**global 不计算局部查询，不加载局部编码器到模型，也不调整 I_LCA2 的消息强度**。原版 Response 注意力、I_LCA6 和亮度重分配在两组中都保留。

## 1　先测全局经验库

在仓库根目录运行，沿用 [Response 的 PyTorch 环境与数据划分](README-bg-local-guides.md)。每个划分使用 `Low/Normal` 或 `low/high` 配对目录。下面示例使用 LOLv2-Real。修改数据路径和已训练的 Response 检查点路径即可。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_response_memory.sh
export BG_SEED=1140625143
export BG_RESPONSE="$OUT/real/response/seed_$BG_SEED/best.pt"

# 只建全局库，跳过局部的 6 次缩略图干预
export BG_BANK="$OUT/real/response_memory/seed_$BG_SEED/global.pt"
bash "$RUN" build real "$DATA" "$OUT" --global-only

# 相同初始权重、种子、数据和训练预算
bash "$RUN" train real "$DATA" "$OUT" off
bash "$RUN" train real "$DATA" "$OUT" global

# 在独立 Test 上评测 Val 选出的 best.pt
bash "$RUN" eval real "$DATA" "$OUT" off --lpips
bash "$RUN" eval real "$DATA" "$OUT" global --lpips
```

- `BG_RESPONSE` 需要本仓库 [bg_local_response](bg_local_response.py) 的 `best.pt` 或 `latest.pt`。使用逐图 β、二阶加权幂平均、几何插值、`--response-mode joint --response-branch both`。如果还没有权重，先用 `bash experiments/run_bg_local_guides.sh train real "$DATA" "$OUT" response` 训练。教师在建库时冻结，学生从这份权重初始化后正常微调。
- 默认读取 `$DATA/Train`、`$DATA/Val`、`$DATA/Test`。可单独设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST`。只有 Train 和 Test 时，先从 Train 按场景留出固定 Val，教师、建库、学生共用同一划分。不要用 Test 选教师、建库或选轮次。
- 建库只运行一次。已有同名文件时请换路径。若后面一定会跑联合组，可以直接去掉 `--global-only` 建完整库，全程共用一个文件。
- 输出在 `$OUT/real/response_memory/seed_$BG_SEED/<模式>/`，包含 `config.json`、`metrics.jsonl`、`best.pt` 和 `latest.pt`。恢复中断训练用 `bash "$RUN" resume real "$DATA" "$OUT" global`，保持原训练参数与经验库。改超参数复跑时用 `BG_RUN=global_t01` 指定新目录，评测时也使用相同的 `BG_RUN`。

## 2　再测局部经验

若上一步只建了全局库，保留原文件，另建完整库。以下命令沿用上一步的环境变量。

```bash
export BG_BANK="$OUT/real/response_memory/seed_$BG_SEED/full.pt"
bash "$RUN" build real "$DATA" "$OUT"
bash "$RUN" train real "$DATA" "$OUT" joint
bash "$RUN" train real "$DATA" "$OUT" gain
bash "$RUN" train real "$DATA" "$OUT" shuffle
bash "$RUN" eval real "$DATA" "$OUT" joint --lpips
```

| 脚本模式 / Python 的 `--memory-mode` | 全局融合 | I_LCA2 的附加调制 | 用途 |
|---|---|---|---|
| `off` | 关闭 | 无 | 等预算原版对照，无需库 |
| `global` | 开启 | 无 | 与 off 比较全局经验收益 |
| `gain` | 开启 | 可学习的统一增益 g | 排除统一放大消息带来的收益 |
| `joint` | 开启 | g 加上局部检索调制 | 与 gain 比较空间调制的额外收益 |
| `shuffle` | 开启 | 将局部投票图循环平移 5 行、7 列 | 与 joint 比较位置对应是否重要 |

**局部经验的消融开关是 `--memory-mode global`**。`--local-mode` 控制原有亮度重分配，建议各组都保持默认 `joint`。脚本中的 `gain` 也可使用全局精简库。Python 入口为 `python -m experiments.bg_local_response_memory train --help`，建库入口为 `python -m experiments.build_response_bank --help`。

每次评测或续训都要使用该训练任务原来的库文件。举例来说，切换到 full.pt 后若想评测之前用 global.pt 训练的组，先将 `BG_BANK` 切回 global.pt。模型检查点保存库的路径与 SHA-256，搬机器时连同库一起复制，通过 `BG_BANK` 指向新路径。评测时从检查点恢复模式和融合超参数。

## 3　训练设置与诊断

脚本默认微调 100 轮，学习率 1e-5，每 5 轮验证。这个预算用于首轮对照，尚未做超参数搜索。可在训练命令末尾加 `--epochs 50 --lr 0.00001 --workers 4`。感知损失和可选 LPIPS 分别需要 VGG19 和 AlexNet 权重。

| 数据集参数 | 裁剪 / batch | 评测与训练差异 |
|---|---|---|
| `real` | 全图 / 1 | lolv2-real 协议，L1、SSIM、Edge 权重为 0，保留感知损失和原局部损失 |
| `v1` | 256 / 8 | lolv1 协议，评测开启 GT-mean，优先使用 eval15 作为 Test |
| `syn` | 全图 / 1 | plain 协议，沿用 Response 的默认损失 |

切换数据集时同步更换数据目录、`BG_RESPONSE` 与 `BG_BANK`，用相应的训练集重新建库。建库打分统一用浮点 RGB、原尺寸、无 GT-mean 的 PSNR，沿用教师检查点的输出门控与增益。日志中正式评测采用原 runner 的 8 位协议，两种分数不能直接比较。

建议先看 `metrics.jsonl` 中每轮训练样本的平均值。

| 字段 | 含义 |
|---|---|
| `beta_cnn`、`beta_bank`、`beta_fused` | 原网络预测、检索建议、实际使用的 β |
| `memory_weight`、`beta_abs_shift` | 实际融合权重、融合前后 β 的平均绝对变化 |
| `message_gain`、`local_strength` | 学到的 g 和 λ，仅在相应模式下记录 |

若 `memory_weight` 和 `beta_abs_shift` 长期接近零，说明检索几乎没有改变亮度坐标。先检查邻居数、建库三档得分的差距及训练集规模，再判断全局经验的作用。可用 `--memory-k 8`、`--memory-temperature 0.2`（dB）和 `--memory-mix 1` 调整检索规模、得分温度和最大融合权重。调参只看 Val。跨种子比较时，记录各组在同一选轮规则下的 PSNR、SSIM 和 LPIPS。

## 4　经验如何建立和使用

**全局库决定亮度坐标。** 每张训练图使用 160×240 的低光缩略图提取 52 维统计特征，包括通道分布、局部亮度反差及亮度对 β 的响应。冻结教师，分别将 β 设为 0、0.5、1，保存三次全图恢复的 PSNR。GT 只用于离线打分和正常训练监督，查询特征只取低光输入。

检索时在允许使用的库内标准化特征，默认选最近的 8 张。各档相对 β=0.5 的平均增益减去一个标准误，经 softmax 得到三档概率。按概率加权得到连续的 β 建议。邻居距离、前两档概率差、邻居意见一致性和输入轻微平滑前后的稳定性共同决定融合权重。

```text
β_bank  = 0.5 p(0.5) + p(1)
w       = memory_mix × confidence
β_fused = β_cnn + w × (β_bank − β_cnn)
```

没有有效邻居或三档无差别时，w 为零。融合后的同一个 β 用于 HVI 编码、原版 Response 注意力计算、局部亮度恢复及逆变换。检索本身不参与反向传播，原 β 预测器仍由恢复损失更新。

**局部库判断哪里适合加强跨分支消息。** 每档 β 下，用冻结教师提取 LCA2 交互前的 HV 与 I 特征。在整幅缩略图上分别将 I_LCA2 的 CAB 消息乘以 0.9 和 1.1，得到两份输出。每个重叠区域记录 144 维特征及两份输出的局部误差差值。正值表示在该次干预中加强消息后局部误差更小。该分数来自整图干预，不能证明只调整单个区域也有同样的因果效果。

训练和推理使用库内冻结的前段编码器，避免学生更新后查询特征与库特征失配。仅在全局入选的图中做局部余弦匹配，分别读取相邻两档 β 的经验并线性插值。将邻居的有符号增益均值除以绝对增益均值加 0.001，得到 10×15 的投票图 r。双线性采样到当前裁剪对应的 1/4 分辨率，再做空间去均值。

```text
I_LCA2 的 CAB 消息倍率 = 1 + g + λ × (r − mean(r))
```

g 和 λ 从零开始学习。调制只作用于 I_LCA2 残差相加前的消息，保留原有 HV_LCA2、I_LCA5 旁路和 I_LCA6。局部特征用 FP16 存储，每张约 127 KiB，另有增益、全局统计和一份共享编码器。

## 5　避免数据泄漏与复现

- 训练时排除自身、低光或 GT 像素完全相同的记录，以及可选的同场景记录。标准化、全局打分、局部匹配都排除这些样本。建库至少需要两个独立组。
- 如果同一场景有多张不同曝光、不同裁剪的图片，建库时追加 `--scene-map scenes.csv`。CSV 必须覆盖每个训练低光文件名一次。相似场景无法仅靠像素哈希自动识别，划分 Train、Val、Test 时也需要按场景分开。
- 训练启动时校验训练图像内容与排序，训练及评测均检查库与验证或测试图像有无完全重复。更换训练集或教师后建议重新建库。推理只需要低光输入、训练后的模型与匹配的库，无需新图的 GT 或原教师文件。

```csv
low,scene
low00001.png,room01
low00002.png,room01
low00003.png,street02
```

回归测试在仓库根目录执行。

```bash
python -m unittest discover -s tests -p '*memory*.py'
```
