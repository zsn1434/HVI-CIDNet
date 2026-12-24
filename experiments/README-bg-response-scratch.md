# BG Local Response 从零训练

**没有 Response 权重时，先比 `fixed` 和 `online`。** 两组的模型均随机初始化，经验库从空开始。每组启动一次，首次建库、检索、训练和定期验证都在同一个训练进程完成。原有的 [离线建库与微调入口](README-bg-response-memory.md) 仍可用。

| 训练方式 | 首次经验来源 | 后续更新 | 外部文件 |
|---|---|---|---|
| `fixed` | 学生前 10 轮训练后的模型 | 固定首份库 | 无需外部库或 Response 权重 |
| `online` | 同 fixed | 默认每 50 轮重新测量 | 无需外部库或 Response 权重 |
| `offline`（额外对照） | 之前由教师建立的库 | 始终固定 | 需已有库，学生仍随机初始化 |

## 直接运行

在仓库根目录，使用现有 HVI-CIDNet 环境。数据目录包含 Train、Val、Test，每份使用 Low/Normal 或 low/high 配对目录。若只有 Train 和 Test，先从 Train 按场景固定留出 Val，两组使用相同划分。可通过 `BG_TRAIN`、`BG_VAL` 和 `BG_TEST` 覆盖目录。

下面用 LOLv2-Real 比较全局 β 检索。两条训练命令互相独立，可以分到两张 GPU。若只关心全局与局部联合效果，将两组的 `global` 一起换成 `joint`。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_response_scratch.sh
export BG_SEED=1140625143

bash "$RUN" train real "$DATA" "$OUT" fixed  global
bash "$RUN" train real "$DATA" "$OUT" online global
```

两组都不读 `BG_RESPONSE` 或 `BG_BANK`。脚本默认保留 Response 的 VGG19 感知损失，只有损失网络需要预训练权重。若服务器没有任何权重，可在**两条**训练命令末尾都加 `--perceptual-weight 0 --l1-weight 1`，用 L1 替代感知损失。此时训练目标与旧 Real 实验不同，建议重跑同设置的 `off` 作为对照。评测可选的 `--lpips` 需要 AlexNet LPIPS 权重。

| 数据集参数 | 训练轮数 | 输入 / 批量 | 原版评测协议 |
|---|---:|---|---|
| real | 1500 | 整图 / 1 | lolv2-real |
| v1 | 1500 | 256 裁剪 / 8 | lolv1，GT-mean，优先用 eval15 评测 |
| syn | 500 | 整图 / 1 | plain |

初始学习率 1e-4，每 10 轮验证一次。GPU 分配、种子和超参数例如 `CUDA_VISIBLE_DEVICES=1 BG_SEED=2009891128 bash "$RUN" train real "$DATA" "$OUT" online joint`。在同一方式和模式下调整超参数时，用 `BG_RUN=实验名` 避免覆盖已有目录。续训和评测使用相同的 `BG_RUN`。

## 如何比较

先跑 `fixed global` 与 `online global`，隔离更新经验库带来的变化。有余力时加下面的对照。

```bash
# 原版 Response 等预算随机初始化。off 不建库，跑一组就够
bash "$RUN" train real "$DATA" "$OUT" online off

# 加入局部检索
bash "$RUN" train real "$DATA" "$OUT" fixed joint
bash "$RUN" train real "$DATA" "$OUT" online joint
```

第五个位置选择库的来源与更新方式，第六个位置选择消融模式。模式含义与 [经验库说明](README-bg-response-memory.md) 一致。`global` 只融合逐图 β，`gain` 额外学习统一消息增益，`joint` 在增益上再叠加空间调制，`shuffle` 平移局部投票图做位置对照。要判断局部检索是否优于统一增益，比较同一来源的 `gain` 与 `joint`。

### 对比验证日志

```bash
BASE="$OUT/real/response_scratch/seed_$BG_SEED"
python -m experiments.compare_response_scratch \
  "$BASE/fixed/global" "$BASE/online/global" --from-epoch 61 --tail 5
```

默认第 11 轮开始前首次建库，第 61 轮开始前两组才首次分化。脚本只取共同验证过的轮次，按各组最高 PSNR 选取同轮 SSIM 和可用的 LPIPS。另列最后 5 个共同验证点的平均 PSNR 与相对第一组的差值。默认每 10 轮验证，第 70 轮才有首次更新后的正式对比。修改预热或间隔后同步调整 `--from-epoch`。训练尚未到首次分化时，两组指标接近属于预期。

### 续训和最终评测

```bash
# 训练中断后使用，保留原训练参数
bash "$RUN" resume real "$DATA" "$OUT" online global

# 用 Val 的 best.pt 在独立 Test 上评测
bash "$RUN" eval real "$DATA" "$OUT" fixed  global --lpips
bash "$RUN" eval real "$DATA" "$OUT" online global --lpips
```

`fixed` 和 `online` 都把当轮的库、局部检索编码器、融合强度和最近刷新轮次写入对应的 `latest.pt` 和 `best.pt`。只需复制检查点即可评测，不需要原训练集或额外库文件。评测使用所选检查点当时的库。若最佳轮次落在预热期，日志会显示 `last_refresh=0`，该模型没有使用检索。可额外指定 `BG_CHECKPOINT="$BASE/online/global/latest.pt"` 检查末轮表现。不同种子分别比较，避免在 Test 上挑轮次。

## 经验库如何更新

1. 首次建库前采用普通 Response 前向与损失。用同一初始种子、数据顺序和训练配置，保持两组前期条件一致。
2. 到达建库轮次时，当前学生临时切换到评测模式，关闭梯度和已有检索，读取 Train 的原尺寸配对图。在 β 为 0、0.5、1 时测量各图 PSNR。只有 `joint` 与 `shuffle` 另外计算缩略图上增强或减弱 I_LCA2 消息的局部收益。测量后继续使用原优化器和学习率计划。
3. 首份库直接使用测量值。后续刷新时，默认将新测量的全局得分、局部增益各按 75% 新值与 25% 历史值融合。局部特征和查询编码器整套同步替换，防止新旧特征坐标混用。更新按整轮进行，每次会额外遍历 Train，`online` 用时通常更长。
4. 前 10 个启用轮次，逐步放大全局 β 检索权重和局部消息调制。实际 β 融合仍受邻居距离、意见一致性及输入扰动稳定性约束。查询时仅使用低光图，排除自身、像素重复和已标记的同场景样本。建库至少需要两个独立场景组，可追加 `--scene-map scenes.csv`，格式见[建库说明](README-bg-response-memory.md)。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--online-warmup` | 10 | 首次建库前的训练轮数。短实验自动缩至总轮数的 1/10，至少 1 轮 |
| `--online-refresh` | 50 | online 的更新间隔。fixed 由脚本固定为 0，只建一次 |
| `--online-ramp` | 10 | 检索强度从 0 逐渐增至 1 所需轮数 |
| `--online-history` | 0.25 | 更新时旧得分和增益的占比，设为 0 可完全替换 |

这些是起始实验设置，尚未经过正式训练调优。可在 `metrics.jsonl` 查看 `bank_refreshed`、`last_refresh`、`memory_strength`、实际的 `memory_weight` 和 `beta_abs_shift`。若训练总轮数不超过预热长度，检索不会启用。

## 兼容已有教师库

如果已有其他 Response 模型建立的全局或完整库，可单独做随机初始化学生与固定外部库的对照。库的训练数据和排序须与当前训练目录一致。

```bash
BG_BANK=/path/to/bank.pt bash "$RUN" train real "$DATA" "$OUT" offline global
```

`offline` 在续训与评测时也要提供同一库文件。需要从已有教师权重微调时，继续用旧的 [run_bg_response_memory.sh](run_bg_response_memory.sh)。
