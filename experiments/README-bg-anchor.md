# BG Anchor · 场景相对亮度与区域颜色参照

研究问题是，低光图已经给出了哪些区域相对较亮、每个区域的颜色由哪些通道组成，增强网络怎样在改变整体曝光时继续利用这些信息？

三组实验都从 [BG Local Response](bg_local_response.py) 出发，包含完整的 I/HV 双分支、双向 LCA2、粗曝光与色度恢复、I_LCA6 引导的局部亮度重分配及 HV 细校正。每组 2,272,925 个参数，默认从零训练。三组只改变参照的构造方式，共用损失、主干和训练入口。

| 组名 | 要验证的问题 | 粗头如何读取原图 | 细头如何判断颜色变化 |
|---|---|---|---|
| `relative` | 原图中相对明暗与颜色组成能否直接指导恢复？ | 原图区域 I₂、区域 HV、低光与初稿的 Y 排名差 | 同位置低光与预览的 RGB 通道占比差 |
| `transport` | 把原图和预测放到相近的亮度范围再比较，是否更可靠？ | 按初稿明暗排名查询 16 档低光 I₂，保留区域 HV 和 Y 排名差 | 分别用低光 R、G、B 的排名查询预览对应通道的分布，再计算占比差 |
| `consensus` | 两种判断冲突时，减弱校正提示能否减少误改？ | 16 档 I₂ 和区域 HV，只有 Y 与 I₂ 的排名变化同向时才给出额外明暗提示 | 比较直接占比差与通道均值对齐后的占比差，根据方向一致程度和较小幅度给出提示 |

建议先用同一颗种子跑完三组，再用第二颗种子复核。已有的 Response 结果可作外部参照。几组的亮度和颜色设计同时变化，结果反映完整方案的效果，不能单独归因到其中一个设计。

## 1　启动

在仓库根目录使用原 HVI-CIDNet 训练环境。默认损失使用 VGG19 感知特征，第一次使用时需要可用的预训练权重。可选的 `--lpips` 使用 AlexNet LPIPS。Linux 服务器可通过 `BG_PYTHON` 指定虚拟环境的 Python。

每个划分使用 `Low/Normal` 或 `low/high` 配对目录。默认读取 `DATA/Train`、`DATA/Val`、`DATA/Test`，LOLv1 评测优先使用已有的 `DATA/eval15`。目录名不一致时设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 指向各划分的父目录。建议从 Train 固定留出独立验证集，三组共用。若用 Test 每轮选最佳轮次，结果只能用作探索。

### 从零开始，一次顺序运行三组

```bash
RUN=experiments/run_bg_anchor.sh
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_anchor_scratch
export BG_SEED=1140625143
bash "$RUN" train real "$DATA" "$OUT" all --lpips
```

将 `all` 换成任意组名即可单独运行。每个进程使用一张卡，指定 GPU 的示例如下。

```bash
CUDA_VISIBLE_DEVICES=0 bash "$RUN" train real "$DATA" ./results/anchor_single relative
```

### 使用已有 Response 权重

```bash
CKPT=weights/real_bg_local_response_2009891128/best.pt
BG_RESPONSE="$CKPT" BG_SEED=2009891128 bash experiments/run_bg_anchor.sh train real \
  ./datasets/LOLv2/Real_captured ./results/bg_anchor_warm all --lr 0.00001 --lpips
```

仅在新训练时使用 `BG_RESPONSE`。权重必须是 `bg_local_response` 的 runner 检查点。旧 β 预测器被丢弃，模型改用固定 I₂。原粗头和细头保留已有的 6 个输入列，新增参照列和 I 分支排名卷积从零开始。两个头从第一步就读取压缩参照，初始化输出可能与原模型不同。由于两组的额外输入列初始为零，`transport` 与 `consensus` 在训练前可能完全同分。仓库附带的 Real 权重曾使用 Test 选轮，建议将其热启动结果与独立从零训练的成绩分开报告。

### 续训与评测

```bash
BG_SEED=1140625143 bash experiments/run_bg_anchor.sh resume real \
  ./datasets/LOLv2/Real_captured ./results/bg_anchor_scratch all --lpips
BG_SEED=1140625143 bash experiments/run_bg_anchor.sh eval real \
  ./datasets/LOLv2/Real_captured ./results/bg_anchor_scratch all --lpips
```

续训保留初次训练时的学习率、总轮数、裁剪尺寸、批大小、损失和数据路径。热启动任务续训也要保留原先的 `--lr`，去掉 `BG_RESPONSE`。若批量训练中途停止，已启动的组用 `resume`，尚未启动的组用 `train`。评测默认读 `best.pt`。指定其他文件可运行 `python -m experiments.bg_anchor eval --val-dir DATA/Test --checkpoint PATH --eval-protocol lolv2-real`，组名从检查点恢复。

### LOLv1 和 LOLv2-Synthetic

```bash
bash experiments/run_bg_anchor.sh train v1 ./datasets/LOLv1 ./results/bg_anchor_scratch all --lpips
bash experiments/run_bg_anchor.sh train syn ./datasets/LOLv2/Synthetic ./results/bg_anchor_scratch all --lpips
```

| 数据 | 默认轮数 | 裁剪 / batch | 评测协议 |
|---|---:|---|---|
| real | 1500 | 整图 / 1 | lolv2-real，内部增益 0.8，关闭 GT-mean |
| v1 | 1500 | 256 / 8 | lolv1，开启 GT-mean |
| syn | 500 | 整图 / 1 | plain，关闭 GT-mean |

默认学习率 1e-4，每 10 轮验证一次，支持 `--eval-every 1`。Real 沿用原启动脚本的 L1、SSIM、Edge 三项权重为零，开启感知损失。若仅做无 VGG 的管线测试，可在训练命令后添加 `--epochs 1 --crop 64 --batch-size 1 --workers 0 --perceptual-weight 0 --l1-weight 1` 并使用单独的空输出目录。这会改变训练目标和预算，不能与正式成绩直接比较。

## 2　模型细节

### 入口与亮度坐标

以加权均方根 I₂ 作为 HVI 编解码、暗区色度半径和局部亮度监督的共同坐标。固定 β=1，保留 Response 的颜色响应方向与 I_LCA5 原有旁路。场景自适应发生在输入特征和校正参照上。

令 Y = 0.299R + 0.587G + 0.114B。对每幅低光图独立构建 1024 档直方图，查找每个像素的亮度百分位。同档像素取中间排名，减去 0.5 后送入额外的 3×3 卷积，结果加到 IE_block0(I₂)。训练裁剪前先计算整张低光图的分布，裁剪区域仍保留其在场景中的位置。推理只需一张低光图。

### 从初稿到粗校正

低光与初稿在共同视野内分别做区域平均。600×400 输入使用 60×40 采样网格，其他分辨率按约 10 像素一格缩放，参照再用双线性插值连续展开。初稿预览通过关闭评测增益的解码器获得。三组都用低光区域 HV，低光亮度按上表获取。16 档指每幅图的区域 I₂ 排序后取 16 个区间均值，按初稿区域 I 的百分位线性查表。小图样本少于 16 时使用实际样本数。

设主干初稿为 P，恢复出的参照为 Z。粗头读入 [Z, P−Z]，额外的亮度引导卷积再接收一张排名差图。初稿仍经过有梯度的主路径，排名计算不参与反向传播。区域内明暗顺序可能合理地改变，因此不施加排名相等约束。

### 从粗结果到细校正

沿用原模型的 2×2 亮度重分配。将重分配后的 I 与粗 HV 一起解码成预览，再比较同一位置的 RGB 通道占比。归一化前先取区域均值。低光、预览或用于比较的对齐颜色为黑时，颜色提示置零。细头的原图参照只保留区域 I 及全局平均 HV，并另读三个通道的颜色提示，输出两个 HV 残差。主干及最后的亮度重分配仍能访问原始观测。

`consensus` 对标量取同号情况下绝对值较小的一项。对三维颜色差，使用方向余弦的正部乘以两个向量中较小的模长，再乘两个单位向量的均值。两种判断相反时额外提示为零，恢复主路径仍然工作。

GT 只进入原有重建与局部监督损失。LOLv1 的 GT-mean 是另行执行的评测步骤。没有增加辅助损失、经验库、预训练阶段或互补观测分支。

## 3　如何检查模型是否使用了参照

各组写入 `OUT/<dataset>/seed_<seed>/bg_anchor/<group>/`，包含 `config.json`、`metrics.jsonl`、`latest.pt`、`best.pt`。使用相同训练预算，记录同一个最佳验证 PSNR 轮次对应的 SSIM 和 LPIPS，在独立 Test 上复评。

| 训练日志字段 | 含义 |
|---|---|
| `anchor_rank_gap` | 粗头额外接收的区域排名差平均绝对值 |
| `anchor_color_gap` | 细头额外接收的通道占比差平均绝对值 |
| `rank_stem_norm` | I 分支新增卷积权重范数 |
| `rank_guide_norm` | 粗亮度引导卷积新增列的权重范数 |
| `color_guide_norm` | HV 细头新增列的权重范数 |

权重从零增长表示参数进入学习过程。它不能证明这些输入提高了精度。尤其需要关注一致性筛选是否让提示长期接近零，以及 PSNR、SSIM 和 LPIPS 是否跨种子同向变化。

```bash
python -m unittest discover -s tests -p 'test*bg_anchor.py' -v
```

实现位于 [bg_anchor.py](bg_anchor.py) 和 [anchor_reference.py](anchor_reference.py)，启动器为 [run_bg_anchor.sh](run_bg_anchor.sh)。
