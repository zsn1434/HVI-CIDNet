# BG Local Response 三组经验检索实验

统一入口为 [run_bg_response_three.sh](run_bg_response_three.sh)。三组都保留原来的几何亮度坐标、Response 的 LCA2 加权注意力、I_LCA5 旁路和 I_LCA6 亮度重分配。

| 实验名 | 模型初始权重 | 全局 β 经验 | 局部消息调制 |
|---|---|---|---|
| `warm_global` | 已有的 bg_local_response | 用同一份权重建一次库，微调期间固定 | 无 |
| `online_global` | 随机初始化 | 随训练定期更新 | 无 |
| `online_all_lca` | 随机初始化 | 与 online_global 同一更新方式 | 11 个有效 LCA 共享局部查找，各自读取对应的收益 |

**判断多尺度 LCA 有没有收益，比较后两组。** 两组在相同训练预算下只改变局部经验的使用方式。第一组用于看已有模型再微调的效果，初始化、库的更新方式和训练预算都不同。

## 1　启动训练

在仓库根目录运行，使用已有 HVI-CIDNet 环境。例子使用 LOLv2-Real，每条训练命令是一个独立实验。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_response_three.sh
export BG_SEED=1140625143

# 只有第一组需要设置已有 Response 权重
export BG_RESPONSE="$OUT/real/response/seed_$BG_SEED/best.pt"
bash "$RUN" train real "$DATA" "$OUT" warm_global

# 两组 Online 均可在没有任何 Response 检查点和经验库的情况下单独运行
bash "$RUN" train real "$DATA" "$OUT" online_global
bash "$RUN" train real "$DATA" "$OUT" online_all_lca
```

- 数据默认放在 `$DATA/Train`、`$DATA/Val`、`$DATA/Test` 下，每个划分含 `Low/Normal` 或 `low/high` 配对目录。可设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST`。如果只有 Train 和 Test，先从 Train 按场景固定留出 Val。三组用相同划分，测试集仅用于最终评测。
- Warm 的 `BG_RESPONSE` 必须是原 [bg_local_response](bg_local_response.py) 实验的 `best.pt` 或 `latest.pt`，使用逐图 β、二阶几何亮度和 joint/both Response。首次训练自动用 Train 建全局库，随后加载同一份权重微调。若有已有全局库，可设置 `BG_BANK`。更换教师、训练集或场景分组后请换新库路径。
- 所有组的检索都排除训练样本自身及完全重复的输入或目标。若同一场景有不同帧，设置 `SCENE_MAP=/path/to/scenes.csv`，按 [CSV 约定](README-bg-response-memory.md) 覆盖所有训练低光文件。在线训练和续训使用相同分组。验证与测试图不参与建库。
- 可用 `BG_RUN` 指定新的实验目录名，用 `BG_SEED` 更换种子。两组 Online 无需 `BG_RESPONSE` 或 `BG_BANK`。复现实验时也要固定裁剪、批量、损失与评测选项。
- 默认训练损失使用预训练 VGG19，评测加 `--lpips` 时需要 AlexNet LPIPS 权重。若没有 VGG19，训练命令可追加 `--perceptual-weight 0 --l1-weight 1`。对比组应使用相同修改，这会改变原有损失配置。

| 数据集参数 | Warm 训练轮数 | 两组 Online 训练轮数 | 训练输入 / batch | 评测协议 |
|---|---:|---:|---|---|
| `real` | 100 | 1500 | 全图 / 1 | lolv2-real |
| `v1` | 100 | 1500 | 256 裁剪 / 8 | lolv1 + GT-mean，默认优先使用 eval15 评测 |
| `syn` | 100 | 500 | 全图 / 1 | plain |

Warm 默认初始学习率 1e-5，每 5 轮验证。两组 Online 默认 1e-4，每 10 轮验证。更换数据集时同步更换 DATA、数据集参数以及对应的 Warm 权重。

## 2　全局与局部经验如何使用

**全局检索。** 在 Train 的每张原尺寸图像上测量 β 为 0、0.5、1 时的浮点 RGB PSNR，不做 GT-mean。低光缩略图提供 52 维查询特征。检索默认 8 个场景，综合其相对收益及波动，按置信度连续融合经验 β 和网络 β。详见[全局查询与连续融合](README-bg-response-memory.md)。

**在线更新。** 默认先训练 10 轮，第 11 轮开始前用当时的模型首次建库，第 61、111 等轮再次刷新。建库暂时关闭梯度和现有检索。更新时保留 25% 历史得分与增益，局部键和查询编码器同步替换。首次启用后用 10 轮逐渐增大检索强度。可用 `--online-warmup`、`--online-refresh`、`--online-history` 和 `--online-ramp` 修改参数。两组 Online 保持相同设置。

**局部经验仅在第三组启用。** [实现文件](bg_local_response_all_lca.py) 用同一组 144 维 LCA2 前双分支特征匹配区域。对每个 β 和每个有效接收分支，单独把该处注意力消息倍率设为 0.9 和 1.1，其余位置固定为 1。在 160×240 缩略图的 10×15 个重叠区域计算两次输出的误差变化。

```text
区域收益 = 10 log10((弱消息的区域 MSE + 1e-10) / (强消息的区域 MSE + 1e-10))
```

每个区域共用一份检索键，保存 11 个有符号收益。检索时同一匹配位置同时读取 11 个数，按融合 β 的相邻两档插值。正值表示该位置在增强对应消息后误差下降。这里的测量针对整层消息，单个区域独立调节的效果还需额外验证。

| 网格 | I 分支接收 | HV 分支接收 |
|---|---|---|
| 1/2 | I_LCA1、I_LCA6 | HV_LCA1、HV_LCA6 |
| 1/4 | I_LCA2 | HV_LCA2、HV_LCA5 |
| 1/8 | I_LCA3、I_LCA4 | HV_LCA3、HV_LCA4 |

对应收益图按训练裁剪框双线性采样到本层分辨率，再逐图去均值。每处用同样的公式调节残差相加前的 CAB 消息。11 个标量从零学习，初始输出与 Online Global 一致。

```text
实际系数 = 在线启用强度 × 0.05 × tanh(20 × 本层参数)
消息倍率 = 1 + 实际系数 × (本层投票图 − 本层投票图均值)
```

倍率限制在 0.9 到 1.1 之间。LCA2 输出仍只接入对应跳连。I_LCA5 延续主干旁路，HV_LCA5 参与调制。每次刷新每张训练图除 3 次全图打分外，第三组另需 3 × 11 × 2 = 66 个缩略图干预样本。默认用 `--lca-probe-batch 4` 分批处理，显存紧张可调为 1 或 2。仅建库时有这些额外干预，推理时直接检索。每图局部特征与 11 通道收益约占 146 KiB。

## 3　续训、验证与对比

```bash
# 仅在上次训练中断时运行，保持原训练设置
bash "$RUN" resume real "$DATA" "$OUT" online_all_lca

# 三组从 Val 选出的 best.pt 分别评测
for group in warm_global online_global online_all_lca; do
  bash "$RUN" eval real "$DATA" "$OUT" "$group" --lpips
done

# 在共同的验证轮次上比较两组 Online
BASE="$OUT/three/real/response_scratch/seed_$BG_SEED/online"
python -m experiments.compare_response_scratch \
  "$BASE/online_global" "$BASE/online_all_lca" --from-epoch 11 --tail 5
```

- Warm 输出在 `$OUT/three/real/response_memory/seed_$BG_SEED/warm_global`，默认库在上一级的 `global.pt`。续训或评测只需保留原库和对应检查点。
- Online 输出在上例的 `$BASE/组名`。模型和当轮经验库共同写入 `best.pt` 与 `latest.pt`，独立评测无需训练集和额外库文件。若最佳轮次处在预热期，`last_refresh=0`，该检查点未启用经验。
- 日志 `metrics.jsonl` 中，`memory_weight`、`beta_abs_shift` 分别记录全局经验权重和 β 的平均绝对变化。第三组还记录每处 `lca_coefficients` 和 `lca_abs_shift`。后者是实际消息倍率偏离 1 的平均绝对值。若长期接近 0，需要检查对应分支是否真正利用了局部经验。
- 建议按相同种子比较两组 Online 在同轮的 PSNR、SSIM、LPIPS，并看最近多个验证点。Warm 可单独记录最终性能和训练成本，不能据此单独归因于动态建库。

## 4　实现验证

在 CPU 上用 4 对缩小的训练图和 2 对验证图对三组各做了 3 轮流程验证。两组 Online 在启用检索前的日志一致，第三组启用后 11 个位置均记录到非零调制。该检查仅验证代码路径，不代表完整数据集上的恢复收益。

```bash
python -m unittest discover -s tests -p 'test_response_all_lca.py'
python -m unittest discover -s tests -p 'test_run_bg_response_three.py'
```
