# BG Local Response 三组动态经验库实验

**Response 权重决定模型从哪里开始训练，刷新周期决定经验库多久更新一次。** 三组都自动建立并更新全局库和局部库，无需先运行离线建库脚本。训练结束后，两个库随模型一起保存。

| 启动名 | 初始权重 | 局部经验调节的接收分支 | 默认建库轮次（轮开始前） |
|---|---|---|---|
| `warm_lca2` | 已有 `bg_local_response` | I_LCA2、HV_LCA2 | 1、51 |
| `online_lca2` | 随机初始化 | I_LCA2、HV_LCA2 | 11、61、111… |
| `online_all_lca` | 随机初始化 | 全部 11 个有效位置，跳过 I_LCA5 | 11、61、111… |

比较局部经验的作用范围，选后两组。它们使用相同的训练预算、区域匹配和消息调节规则。Warm 组用于测试已有 Response 继续微调的效果，默认轮数、学习率和启用时机也不同，不能把差异全部归因于初始化。

## 一张训练图如何变成经验

以一张配对的低光图和正常曝光图为例。建库时暂时关掉已有检索，固定当前权重，不更新梯度。程序用同一张低光图试几种恢复方式，用对应的训练集 GT 打分。

| 记录 | 用什么匹配相似样本 | 用什么判断哪种处理更好 |
|---|---|---|
| 全局 | 从低光缩略图提取 52 个统计量，包括亮度、RGB 通道占比和亮度坐标响应 | 在原尺寸图上分别用 β = 0、0.5、1 恢复，记录三次 RGB PSNR。建库时不做 GT-mean |
| 局部 | 用 LCA2 交互前的亮度和色度特征，为每个区域提取 144 维特征 | 每个 β 下只改变一个接收分支的消息强度，比较 0.9 倍和 1.1 倍两次恢复的区域误差 |

**两条消息分别测量。** 先只改变 I_LCA2 接收的消息，其他位置保持 1 倍。再只改变 HV_LCA2 接收的消息。每次都在 160×240 缩略图上恢复整张图，分别统计 10×15 个重叠窗口的误差。测到的是整条消息变化对各区域的影响，不能据此认定单独调一个区域也能得到相同收益。

例如，小样本测试中 `low00001.png` 在 β = 0.5 时，第 136 个窗口（从左到右、从上到下编号）的两条记录是：

| 接收分支 | 强消息相对弱消息的区域 PSNR 变化 | 该次测量结果 |
|---|---:|---|
| I_LCA2 | +0.00669 dB | 强消息误差更小 |
| HV_LCA2 | −0.00155 dB | 弱消息误差更小 |

同一区域可以给两个分支不同的建议。这里的数值来自缩小的图像和短训权重，只用于说明记录的含义。模型会结合多个相似样本投票，单条记录不决定最终倍率。

## 固定库和动态库如何生成

- **旧固定库**使用一份已训练的 Response 权重，对 Train 测量一次。随后微调网络时，查询始终使用这份记录。旧版只做全局检索时只记录三档 β 的得分。旧版可选局部检索只测 I_LCA2。详见[原离线流程](README-bg-response-memory.md)。
- **当前动态库**在每次刷新时用当时的网络对同一批 Train 重新测量。首次直接采用新结果，之后默认取 75% 新分数和 25% 旧分数，全局分数和局部收益都更新。局部特征与提取它们的编码器一起替换，防止查询和记录使用不同的特征空间。全局统计量来自低光输入本身。
- **更新时机**由 `--online-refresh` 控制，默认每 50 轮刷新一次。Warm 直接用加载的权重首次测量。两组从零训练的版本默认先训练 10 轮，随后用 10 轮逐渐增加检索强度。缩短总轮数时，默认预热轮数最多为总轮数的十分之一，至少 1 轮。设置 `--online-refresh 0` 可单独验证首次建库后固定记录的效果。

同一张训练图的全局记录示例。为快速验证，两轮小样本测试临时设为每轮都刷新。

| 测量时机 | β = 0 | β = 0.5 | β = 1 |
|---|---:|---:|---:|
| 加载 Response 后首次建库，与同权重离线全局记录一致 | 7.3037 | 7.2984 | 7.2947 |
| 训练一轮后再次建库，已混入 25% 历史分数 | 7.3188 | 7.3144 | 7.3119 |

## 新图如何使用两份经验

1. **选择全局亮度坐标。** 仅根据低光图查询最多 8 张相似训练图。将三档 β 的相对收益和波动转成连续的经验 β。邻居距离远、分数接近、意见分散或输入轻微平滑后建议变化大时，经验权重会下降，更多保留网络原有的 β。
2. **调节局部交互。** 在这些相似训练图中匹配区域。根据融合后的 β，在相邻两档之间插值，汇总每个接收分支的有符号收益。各层共用匹配位置，各自读取对应的收益。
3. **应用到注意力消息。** 将投票图对齐到裁剪框和当前层分辨率，去除空间均值。每个接收分支用独立的可学习系数调节残差相加前的 CAB 输出。系数从零开始，消息倍率初始为 1，范围为 0.9 到 1.1。原有 LCA2 加权注意力、跳连和 I_LCA6 的亮度重分配保持不变。

训练时排除样本自身、重复的输入或目标、以及同一场景组。验证和测试只查检查点里的经验，GT 不参与检索。评测中的 GT-mean 是单独的指标协议。

## 启动训练

在仓库根目录运行。下面用 LOLv2-Real 示范，每条训练命令都是一次独立实验。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_response_three.sh
export BG_SEED=1140625143

# 仅第一组首次训练需要已有 Response 权重
BG_RESPONSE="$OUT/real/response/seed_$BG_SEED/best.pt" \
  bash "$RUN" train real "$DATA" "$OUT" warm_lca2

# 从零开始，分别调节 LCA2 双分支和全部有效分支
bash "$RUN" train real "$DATA" "$OUT" online_lca2
bash "$RUN" train real "$DATA" "$OUT" online_all_lca
```

- 数据默认使用 `$DATA/Train`、`$DATA/Val`、`$DATA/Test`，每个划分含 `Low/Normal` 或 `low/high` 配对目录。可设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST`。若缺 Val，从 Train 按场景留出验证集。Warm 权重也应使用一致的数据划分，避免验证或测试图参与训练。
- 若同一场景有多帧，设置 `SCENE_MAP=/path/to/scenes.csv`，列为 `low,scene`，覆盖全部训练低光文件名。至少需要两组训练场景。续训时保持分组不变。
- Warm 使用逐图 β、二阶加权幂平均、几何插值、joint/both Response 的 `best.pt` 或 `latest.pt`。不需要 `BG_BANK`。两组 Online 无需任何 Response 权重。默认感知损失使用预训练 VGG19，若没有相应权重，可给所有组统一追加 `--perceptual-weight 0 --l1-weight 1`，这会改变训练损失。
- 每次刷新每张图需要 3 次全图打分，另加 12 个缩略图干预样本（双分支）或 66 个（全层）。默认 `--lca-probe-batch 4`，显存紧张可调为 1 或 2。推理没有这些额外试验。

| 数据集 | Warm 轮数 | 两组 Online 轮数 | 训练输入 / batch | 评测协议 |
|---|---:|---:|---|---|
| `real` | 100 | 1500 | 全图 / 1 | lolv2-real |
| `v1` | 100 | 1500 | 256 裁剪 / 8 | lolv1 + GT-mean，默认优先使用 eval15 |
| `syn` | 100 | 500 | 全图 / 1 | plain |

Warm 默认初始学习率 1e-5，每 5 轮验证。两组 Online 默认 1e-4，每 10 轮验证。更换数据集时同步更改 DATA、数据集参数和 Warm 权重。

## 续训、评测与比较

```bash
# 中断后用原训练参数续训，Warm 也无需再提供原始 Response 权重
bash "$RUN" resume real "$DATA" "$OUT" warm_lca2

# 分别评测按验证集 PSNR 选出的 best.pt
for group in warm_lca2 online_lca2 online_all_lca; do
  bash "$RUN" eval real "$DATA" "$OUT" "$group" --lpips
done

# 在共同的验证轮次上比较两组从零训练的版本
BASE="$OUT/three_dynamic/real/seed_$BG_SEED"
python -m experiments.compare_response_scratch \
  "$BASE/online_lca2" "$BASE/online_all_lca" --from-epoch 11 --tail 5
```

- 输出目录为 `$OUT/three_dynamic/$dataset/seed_$BG_SEED/$group`，可用 `BG_RUN` 替换末级目录。原来的 `warm_global` 和 `online_global` 没有双分支局部收益，不能当成新实验续训。旧全层检查点可用 `BG_CHECKPOINT` 指定路径评测。
- `latest.pt` 用于续训，`best.pt` 用于评测。两个文件都保存各自轮次的经验库和启用强度。若最佳轮次落在预热期，评测会沿用当时未启用检索的状态。加 `--lpips` 需安装 LPIPS 并准备 AlexNet 权重。
- 查看 `metrics.jsonl` 的 `bank_refreshed` 和 `last_refresh` 确认更新轮次。用 `beta_abs_shift` 检查经验实际改变了多少 β，用 `lca_abs_shift` 检查各分支的倍率偏离 1 的平均幅度。建库成功不代表经验对恢复质量已有贡献。

[测量过程](build_response_bank.py) · [刷新与保存](bg_local_response_online.py) · [连续检索](memory_retrieval.py) · [分支调制](bg_local_response_all_lca.py)
