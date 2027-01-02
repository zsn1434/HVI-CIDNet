# I₂ + Hue 的四组粗细校正实验

四组分别从 `bg_light_prior / i2_hue_residual` 出发。保留二阶亮度 I₂、Hue 特征残差注入、双分支 LCA 和原有 RGB/HVI 训练目标。I_LCA5 继续旁路。四组相互独立，无需依次加载前一个版本的权重。推理均只输入一张低光图。

| 组名 | 改了什么 | 相对基线新增参数 | 训练数据 |
|---|---|---:|---|
| `dual_chroma` | 从共享细头特征分别生成区域颜色与高频细节，引入全分辨率 HV 解码特征 | 152,203 | 三个数据集 |
| `selective_direction` | 让原 Selective 的颜色变化线索分别控制增色、减色、色相切向调整 | 20,099 | 三个数据集 |
| `exposure_consistency` | 在训练时约束同一 GT 对应的不同低光输入，比较粗校正后的区域 I₂ | 0 | 需要重复 GT，优先 Real |
| `scene_selective` | 用 Scene B 估计全图保护比例，再由 Selective 将保护分给不同区域 | 20,034 | 三个数据集 |

基线包含 2,264,828 个参数。参数量按模型的 `parameters()` 统计，含训练期 Hue 辅助头。效果以实际训练和独立评测为准。

## 从零开始完整训练

在仓库根目录运行。沿用现有实验环境，首次运行感知损失和 LPIPS 需要能读取或下载 VGG19 和 AlexNet 权重。主模型默认随机初始化。启动入口为 [run_bg_hue_refine.sh](run_bg_hue_refine.sh)，使用 [共用训练脚本](run_bg_hue_reconstruction.sh) 的数据与评测设置。

将下面的数据路径改为本机目录。默认查找 `Train/Low`、`Train/Normal`，验证和测试分别用 `Val` 和 `Test`。也支持 `low/high` 和 LOLv1 的 `our485/eval15`。可在每条命令前单独设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST`，均指向包含一对图像子目录的目录。

```bash
RUN=experiments/run_bg_hue_refine.sh
REAL=/data/LOLv2/Real_captured
SYN=/data/LOLv2/Synthetic
V1=/data/LOLv1
OUT=./results/i2_hue_refine

# 只打印命令，核对路径、种子和超参数，不读数据
DRY_RUN=1 BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips

# 每行在当前设备顺序跑完所选组。两颗 Real 种子各 4 组，Syn 和 LOLv1 各 3 组，共 14 个任务
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train v1 "$V1" "$OUT" all --lpips
```

`all` 在 Real 上包含全部四组，在 Syn 和 LOLv1 上只跑三组颜色实验。若你的其他训练集确实有不同低光输入共享完全相同的 GT，可以显式选择 `exposure_consistency`。没有有效配对时会报错。不会将同一张低光图复制两次或人为压暗来代替真实配对。

### 只跑一组

下面四行是上面 Real 第一颗种子的等价拆分。与 `all` 二选一，避免重复写入同一组。

```bash
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" dual_chroma --lpips
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" selective_direction --lpips
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" exposure_consistency --exposure-weight 0.1 --lpips
BG_SEED=1140625143 bash "$RUN" train real "$REAL" "$OUT" scene_selective --lpips
```

| 数据集 | epoch | 裁剪 / batch | 有验证集时的评测间隔 | 默认评测 |
|---|---:|---|---:|---|
| Real | 1500 | 整图 / 1 | 1 | RGB 限幅后乘 0.8 |
| Syn | 500 | 整图 / 1 | 10 | 原始 RGB |
| LOLv1 | 1500 | 256×256 / 8 | 10 | 饱和度门 1.3 和 GT-mean |

三组数据均沿用 Adam、初始学习率 0.0001、余弦衰减、感知损失权重 0.01、HVI 权重 1 和 Hue 辅助权重 0.01。Real 的 L1、SSIM 和边缘权重为零，另两组分别为 1、0.5、50。评测倍率和 GT-mean 不参与训练或保护判断。LOLv1 报告结果时请注明协议。

### 验证、续训与评测

结果保存在 `OUT/数据集/seed_种子/bg_hue_refine/组名/`。每轮更新 `latest.pt` 和 `metrics.jsonl`。提供独立 `Val` 或 `BG_VAL` 时，验证 PSNR 创新高会保存 `best.pt`。评测优先读取 best.pt，找不到时回退至 latest.pt。若从 Train 中划分验证集，建议按参考图分组，避免同场景出现在两边。请勿用 Test 选轮。

```bash
# 单组或整批中断后续训。保持原来的种子、路径、总轮数、学习率和损失权重
BG_SEED=1140625143 bash "$RUN" resume real "$REAL" "$OUT" exposure_consistency --lpips
BG_SEED=2009891128 bash "$RUN" resume real "$REAL" "$OUT" all --lpips

# 完成训练后运行
BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=2009891128 bash "$RUN" eval real "$REAL" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval syn "$SYN" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" eval v1 "$V1" "$OUT" all --lpips
```

`resume all` 对已有 latest.pt 的组续训，对尚未启动的组做初始化。需要改变训练配置时使用新输出目录。可用 `BG_PYTHON` 指定 Python 路径。多卡并行时可给不同组设置不同的 `CUDA_VISIBLE_DEVICES`，不要同时对相同输出路径写入。

### 可选的基线权重微调

用 `--init-i2-hue` 加载同数据集的原版 `i2_hue_residual` 检查点，随后训练全网。示例为 10 轮短训。正式比较建议优先从零训练，历史权重曾用于测试集选轮。

```bash
RPT=weights/real_bg_light_prior_i2_hue_residual_2009891128/best.pt
SPT=weights/syn_bg_light_prior_i2_hue_residual_1140625143/best.pt
WARM=./results/i2_hue_refine_warm
BG_SEED=2009891128 bash "$RUN" train real "$REAL" "$WARM" all \
  --init-i2-hue "$RPT" --lr 0.00001 --epochs 10 --lpips
BG_SEED=1140625143 bash "$RUN" train syn "$SYN" "$WARM" all \
  --init-i2-hue "$SPT" --lr 0.00001 --epochs 10 --eval-every 1 --lpips
```

微调后单组续训去掉 `--init-i2-hue`。微调整批续训时，可给 `resume all` 再传同一初始化路径，仅尚未启动的组会加载它。

## 各组如何工作

### 1. dual_chroma

原细头将低光 HVI 与粗稿相对输入的变化拼接，得到 16 通道的共享特征。这里在最后一层之前拆分两个独立的输出路径。

- 区域路径将共享特征和 36 通道 HV 解码特征降到 1/4 分辨率。用膨胀率 1、2、3、1 的卷积预测两个 HV 偏移与一个增益。偏移幅度限为 0.12，增益在 0.5 到 1.5 之间。逐级双线性上采样得到区域项。
- 细节路径在原分辨率结合共享特征与压缩后的 HV 解码特征，使用两个不同感受野的深度卷积。输出减去两次均值池化再上采样的平滑分量。该操作抑制慢变化，不保证每个 4×4 区域严格零均值。
- 两项相加只更新 HV，保留粗稿 I₂。加载基线时复制原细头投影权重给独立细节投影，新偏移初始化为零，增益从 1 开始，初始结果在浮点误差内与基线相同。

日志 `region_gain` 为平均区域增益，`region_abs`、`texture_abs` 为两项的平均绝对幅度。用同一权重比较两条路径的贡献。

```bash
for mode in model region_only detail_only; do
  BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" dual_chroma --readout "$mode" --lpips
done
```

### 2. selective_direction

沿用 [Selective 的 13 个观测量](README-bg-hue-fine.md)，比较低光、粗稿和候选细稿在消除亮度收缩后的颜色变化。以粗稿 HV 为轴，把细头 1/4 尺度的平滑更新分成向外、向内、切向三部分。接近中性灰时没有可靠的色相轴，未投影的分量归入余项。切向表示一阶色相变化，实际解码仍可能改变饱和度。

三个增益均从 1 开始。向外和切向范围为 0.5 至 1.5，向内范围为 0.25 至 1.15，允许更大幅度地减弱过度减色。细头原有的高频项保持不变。日志记录 `outward_gain`、`inward_gain`、`tangent_gain` 和图内增益标准差 `gain_spatial_std`。

```bash
for mode in model original mean roll; do
  BG_SEED=1140625143 bash "$RUN" eval v1 "$V1" "$OUT" selective_direction --readout "$mode" --lpips
done
```

`original` 直接输出当前细头的原始增量。`mean` 用每个方向自身的更新能量对增益求逐图加权平均，消除空间变化。`roll` 将系数图沿两个空间轴各平移半幅，保留系数分布，但不保证和原方向匹配后的加权平均不变。

### 3. exposure_consistency

[ScenePairs](hue_scene_pairs.py) 仅扫描训练目录。按 GT 解码后的 RGB 尺寸和像素哈希分组，排除内容完全相同的低光副本。相同 GT 是共享恢复目标的依据，无法证明实际拍摄的曝光档位。首轮前会打印可用输入数、总输入数和匹配场景数。也可以先单独检查数据。

```bash
python - "$REAL/Train" <<'PY'
from pathlib import Path
import sys
from experiments.hue_scene_pairs import ScenePairs
pairs = ScenePairs(Path(sys.argv[1]))
print("匹配场景数", pairs.paired_groups, "有效输入", pairs.paired_count, "总输入", len(pairs))
PY
```

所有样本都保留原训练目标。对同场景的不同低光输入同步裁剪和翻转，按种子与轮次轮换配对。只为有效样本多做一次无梯度的同伴前向，到粗头为止。每张同伴图也会作为主样本参与监督。验证和推理不需要同伴图。

在解码和限幅前，对两张粗稿 I₂ 做 8×8 均值池化，再计算 Smooth L1，转折点为 0.02。训练总损失增加 `exposure_weight × 批内有效比例 × 有效配对的平均损失`，默认权重 0.1。记录 `pair_fraction` 和有效样本的 `exposure_loss`。把权重设为 0 可以跑相同数据顺序的独立重训对照，使用另一输出目录。

```bash
BG_SEED=1140625143 bash "$RUN" train real "$REAL" ./results/i2_hue_pair_control \
  exposure_consistency --exposure-weight 0 --lpips
```

### 4. scene_selective

沿用 [Scene B](README-bg-hue-consistency.md) 的输入颜色可信度与两种候选解码，计算一张图或一个训练裁块的保护比例 b。b 越大，撤回的低频减色越多。只干预向内分量，其他方向和高频项保持原样。

Selective 预测区域偏好 u，经过 tanh 后取值在 −1 到 1 之间。对每张图，用向内分量长度的平方加权求均值，最终区域保护比例为 `b + 0.5 × b × (1 − b) × (u − 加权均值)`。比例保持在 0 到 1 之间，1/4 网格上的加权平均仍为 b。该约束不延伸到 RGB 解码和限幅之后。

局部输出层零初始化，初始行为等价于同参数的 Scene B。日志记录 `protection_mean`、区域相对全图比例的平均绝对偏移 `spatial_change` 和正则强度 `tau`。

```bash
for mode in model original scene roll; do
  BG_SEED=1140625143 bash "$RUN" eval real "$REAL" "$OUT" scene_selective --readout "$mode" --lpips
done
```

`scene` 只保留当前权重的全图保护，`roll` 先平移区域偏好再做加权中心化，`original` 完全关闭保护。以上评测对照只反映当前权重对某条路径的依赖，不能替代独立重训。

## 自检

```bash
python -m unittest discover -s tests -p 'test_bg_hue_refine.py' -v
python -m unittest discover -s tests -p 'test_hue_scene_pairs.py' -v
```

[训练入口](bg_hue_refine.py) · [校正模块与损失](hue_refine.py) · [场景配对](hue_scene_pairs.py)
