# I₂ + Hue 的三组区域色度校正实验

三组都沿用 `i2_hue_residual` 的 I₂ 坐标、Hue 特征补偿、LCA、粗头及原细头权重。只改变粗校正之后如何把细头的 HV 增量合成到图像。粗头产生的 I 在本步骤保持不变，I_LCA5 继续旁路。

| 组名 | 低频颜色怎么处理 | 新增参数 |
| --- | --- | ---: |
| `split` | 所有图像和区域学习共用一个系数，H、V 同比例调整 | 1 |
| `bilateral` | 根据图像位置和粗 I₂，在双边网格中查询区域系数及 HV 仿射变换 | 154,440 |
| `selective` | 比较低光、粗稿和候选细稿的颜色变化，预测每个区域的系数 | 20,033 |

首次加载相同的旧权重时，三组都准确复现低频保留 75% 的对照。这个起点来自 Real 的预实验。它在 Syn 和 LOLv1 上是否合适仍要验证。三组的可学习系数均允许高于 1。

## 快速开始

在仓库根目录或独立代码包的根目录运行。已有项目环境可以直接使用。独立包需要 PyTorch、torchvision、numpy、Pillow、opencv-python、einops、huggingface_hub、tqdm 和 lpips。测试环境为 Python 3.12、PyTorch 2.7.1、torchvision 0.22.1。首次训练或评测时需能下载或已缓存 VGG19 和 AlexNet 预训练权重。代码包不含数据集或模型权重。

每个数据集包含 Train、可选的 Val 和 Test，各目录下放 Low/Normal 或 low/high。LOLv1 也支持 our485 与 eval15。可以用 BG_TRAIN、BG_VAL、BG_TEST 分别指定路径。没有 Val 时，训练保存 latest.pt，评测自动回退到它。需要 best.pt 时请指定独立验证集，勿用 Test 选轮。

### 先跑一次短对照

建议先用同一份 Real 权重冻结旧网络，只学习区域系数或颜色变换。这样训练后切换原始输出和 0.75 对照时，基线参数仍与加载的权重一致。

```bash
RUN=experiments/run_bg_hue_fine.sh
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1
OUT=./results/hue_fine_probe
REAL_PT=weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt
SYN_PT=weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt
export BG_SEED=2009891128

# 先打印三个任务的实际命令
DRY_RUN=1 bash "$RUN" train real "$REAL" "$OUT" all --init-i2-hue "$REAL_PT" --calibration-only --epochs 10 --lpips

# 串行训练三组。只跑一组可将 all 换成 split、bilateral 或 selective
bash "$RUN" train real "$REAL" "$OUT" all --init-i2-hue "$REAL_PT" --calibration-only --epochs 10 --lpips

# 测试训练后的三组
bash "$RUN" eval real "$REAL" "$OUT" all --lpips

# 冻结模式下三组共享完全相同的旧模型，只需用其中一组再算两个对照
bash "$RUN" eval real "$REAL" "$OUT" split --readout original --lpips
bash "$RUN" eval real "$REAL" "$OUT" split --readout fixed075 --lpips
```

10 轮仅用于快速筛选。复现上次的固定低频对照用 `fixed075`，无需重新训练到 1500 轮。评测需要新实验目录中已有的检查点。三组都支持 `--readout learned`（默认）、`original`（关闭区域校正）、`fixed075`（只保留低频的 75%）。若解冻主干，后两项衡量同一份新权重的即时差异，不能代替独立重训的基线。

独立包使用者可将旧权重下载到上面的路径，或直接改变量。两份公开权重来自早期用测试集选轮的实验，仅建议用于探索。

- [Real 2009891128](https://raw.githubusercontent.com/zsn1434/HVI-CIDNet/4e71fa4464083820f2b57b46e351263eecd1007f/weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt)
- [Syn 1140625143](https://raw.githubusercontent.com/zsn1434/HVI-CIDNet/4e71fa4464083820f2b57b46e351263eecd1007f/weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt)

### 从零全量训练

沿用上面的变量。每行串行运行三组，四行共 12 个训练任务。默认从零开始，无需旧模型或独立的预训练阶段。

```bash
OUT=./results/hue_fine_full
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train v1 "$V1" "$OUT" all --lpips
```

| 数据集 | 轮数 | 训练输入 | 每批 | 有 Val 时的评测间隔 | 评测 |
| --- | ---: | --- | ---: | ---: | --- |
| real | 1500 | 整图 | 1 | 1 | RGB 乘 0.8 |
| syn | 500 | 整图 | 1 | 10 | 原始 RGB 输出 |
| v1 | 1500 | 256×256 | 8 | 10 | LOLv1 饱和度门、GT-mean |

继承原有双域损失和 Hue 相对明暗辅助监督。Real 默认用 VGG19 感知损失，Syn 与 LOLv1 另启用 L1、SSIM 和边缘损失。LPIPS 只用于评测。若只想载入同数据集的旧模型后全网微调，传 `--init-i2-hue` 并去掉 `--calibration-only`，选择新的输出目录。

### 续训与评测

```bash
# 接上面的 Real 冻结短训，已开始的组读 latest.pt，其余组从给定权重初始化
BG_SEED=2009891128 bash "$RUN" resume real "$REAL" ./results/hue_fine_probe all --init-i2-hue "$REAL_PT" --calibration-only --epochs 10 --lpips

# 续训从零开始的一组，并单独评测
BG_SEED=1140625143 bash "$RUN" resume syn "$SYN" ./results/hue_fine_full selective --lpips
BG_SEED=1140625143 bash "$RUN" eval syn "$SYN" ./results/hue_fine_full selective --lpips
```

单组 resume 不再传初始化权重，保留原先的冻结选项、种子、数据和训练配置。结果在 `OUT/数据集/seed_种子/bg_hue_fine/组名/`，不同配置请用不同 OUT。每轮的 `metrics.jsonl` 额外记录 `gain_mean`（平均区域系数）、`gain_spatial_std`（图内系数的空间标准差再按图平均）和 `shift_abs`（双边网格额外 HV 偏移的平均绝对值）。这三个量是训练批次的统计，不能单独证明性能提升。

## 具体实现

原细头读取低光 HVI 与粗稿相对低光图的增量，给出两通道候选校正 D。两次 2×2 平均池化得到 1/4 尺度的 L，再分两次双线性放大。所有组都保留原本的局部项 `D − U(L)`，将最终增量写为 `D + U((a − 1) × L + b)`。这里 U 表示逐级上采样。坐标的缩放发生在 HV 域，0.75 不等于把输出 RGB 的饱和度乘 0.75。

1. **split** 用一个可训练标量 z 得到 `a = 1.5 × sigmoid(z)`。z 从零开始，b 为零。可学习范围为 0 到 1.5。
2. **bilateral** 从低光 HVI、粗 HVI 和 L 编码约 1/16 尺度的网格。每个位置有 8 个亮度节点。根据粗 I₂ 和空间坐标三线性插值，获得一个系数和一组 2×3 仿射参数。在 1/4 尺度将仿射参数作用于粗 H、V 和常数 1，用 0.12 倍 tanh 限制各通道附加偏移。偏移只作用于 HV。
3. **selective** 比较低光、粗稿和未调节的候选细稿。先消除各阶段亮度收缩，再计算两段饱和度变化、色相方向的点积与叉积、连续降饱和程度。配合输入和粗稿亮度、饱和度、局部校正幅度及方向一致性，共 13 通道。区域网络与全图池化一起预测 a，b 为零。用于判断变化的量停止反向传播，避免通过这些量间接支配主干。最终合成路径仍可反传。

三组启动时的区域系数都是 0.75，额外偏移均为零。全量训练会更新原细头，原细头可能自行改变输出幅度。因此建议先比较冻结后的三种读出方式，再决定是否全量训练。没有引入新 GT 标签。

## 自检

```bash
python -m unittest discover -s tests -p 'test_bg_hue_fine.py' -v
```

测试覆盖原始权重一致性、固定低频读出、冻结及全量梯度、粗 I 保持不变、消色输入、合成图配对和三套数据的批量启动参数。
