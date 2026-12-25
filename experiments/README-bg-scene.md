# Response 冻结观测与 BG 场景通道校正

这里有两条独立的实验路径。第一条直接使用已有的 Real Response 权重，第二条以固定二阶亮度和加性粗细校正为基线，提供可选的训练对照。以下数字全部来自第一条。

## 1. 冻结观测

在仓库根目录使用已有的 PyTorch、NumPy、OpenCV 和 Pillow 环境。权重固定为 `weights/real_bg_local_response_2009891128/best.pt`，脚本检查 SHA-256 并严格加载。输入为 600×400 的 LOLv2-Real Test 图像，支持同一目录下的 `low00775.png` 和 `normal00775.png`，也支持分放在 `Low/` 和 `Normal/` 下。每次使用空的输出目录，100 张图的中间状态约占 1 GB。

```bash
python -m experiments.observe_bg_scene --data /data/Real_captured/Test \
  --out ./results/response_probe --threads 1
```

- `--predict-only` 只读取低光图，生成倍率、各区域投票及中间状态。完整观测也会先保存全部预测，再读取参考图。
- `--skip-coordinates` 跳过更改初始亮度坐标后重新推理的对照。
- `--examples low00775 low00778` 指定保存 PNG 的样本。未指定时默认导出四个样本。

### 测量对象

初步结果 P 取自主干及粗校正之后、细校正之前。最终输出 F 包含原始 Response 的细校正及局部亮度分配。两者均按 Real 评测口径使用 0.8 输出系数，不使用 GT-mean。每个预测是整图共享的 R、G、B 三个乘数。单位倍率 `identity` 对应冻结基线。

- `neutral` 仅通过低光图和 P 估计色偏。先排除过暗和接近截断的 8×8 块，再从低光图中挑选通道差异最小的约 20%，用它们在 P 上的通道中位数估计相对颜色倍率。
- `crop` 从低光图截取 6 个重叠的 240×240 区域，缩小到 120×120 后用同一冻结模型再次增强。比较每个区域缩放前后粗图的通道均方根，取对数倍率中位数。`small` 用整图缩略图替代分区。二者有额外推理开销。其他规则见 `scene_rules.py`。
- `oracle_coarse` 和 `oracle_full` 分别取 GT 与 P、GT 与 F 的逐通道均方根之比。这些倍率仅供事后诊断，不能用于推理，也不保证 PSNR 最优。`common_rgb` 只取三个倍率的几何平均，`color_rgb` 只取除掉该均值后的通道相对倍率。

### 同一倍率放在哪里

| path | 操作 |
| --- | --- |
| rgb | 直接作用于 F，只在最终保存时量化，输出不超过 204 |
| i / hv / hvi | 用改动前后的 HVI 差量更新粗状态，再运行原细头和局部分配。单改 I 时维持归一化色度，单改 HV 时固定亮度 |
| rgb_i / rgb_sqrt | 将粗图逐像素的二阶亮度比等比例乘回 F，或把对数通道倍率减半 |
| coordinate_only | 将二阶权重乘以对应通道倍率的平方后归一化。重新计算输入坐标、HV 半径、LCA2 引导、局部基以及逆变换，整网重跑 |
| coordinate_rgb | 在重跑后的输出上再应用相同 RGB 倍率 |

改变初始坐标的对照按 GT 像素完全相同分组，每组只重跑第一张，以减小重复场景的影响。这里固定 β 预测器，改变二阶权重，并未重新学习 β。单位倍率的回放会自动核验。使用 GT 分组只影响统计和额外计算的样本选择。

### 结果与限制

Real Test 100 张，43 组不同 GT，seed 2009891128，epoch 315。单位倍率相对 `oracle_coarse` 的平均绝对相对误差为 12.30%，近灰法为 12.44%，六区域投票为 14.05%。以下是逐图 PSNR 均值，单位 dB。

| 倍率来源 | 无改动 | 末端 RGB | 中间仅 I | 中间仅 HV | 中间 I + HV | 末端仅亮度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 六区域投票 | 24.862 | 23.875 | 24.064 | 24.784 | 23.961 | 24.033 |
| 近灰区域 | 24.862 | 24.355 | 24.905 | 24.463 | 24.508 | 24.908 |

近灰法仅调整 I 的分组平均变化为 +0.032 dB，95% 分组自举区间为 [−0.077, +0.143]。六区域倍率仅调整初始坐标时为 −0.0005 dB。没有观察到稳定的分支收益。该权重曾按 Test 分数选轮，只能用于探索性诊断。冻结实验无法判断重新训练后的潜力。

`predicted.csv` 和 `votes.csv` 是无 GT 的预测，`targets.csv` 是参考倍率。`gain_errors.csv` 按通道统计相对误差、对数误差和方向正确率。方向只评估参考倍率高于 1.05 或低于 1/1.05 的项，原地不动记半分。`scores.csv` 给出逐图结果，`summary.csv` 按路径汇总。`delta` 相对冻结输出，`coarse_rgb` 行单独相对未改的 P。`vsRGB` 相对同一倍率直接作用于 F。`groupDelta` 先对每组取均值再平均，区间由 5000 次分组自举得到。`color` 为 GT 平均 RGB 大于 25.5 的位置上，归一化 RGB 通道占比的平均绝对误差，单位为百分点。

## 2. 可选的后续训练对照

以下入口从头构建 `bg_relation.i2_additive`，保留其主干、粗头和只调 HV 的细头。没有加载 Response 权重，也不读取冻结实验 CSV。新头末层零初始化，从单位倍率开始。尚无这些训练组的实测成绩。

| 组名 | 检验的问题 |
| --- | --- |
| i2_additive | 无额外倍率的同配方基线 |
| scalar_rgb | 全图只估计公共曝光，三个通道共享一个乘数 |
| cnn_rgb | 全图预测三个通道倍率 |
| scene_rgb | 左、右、上、下半图分别估计三个倍率，融合后只应用到输出端 |
| scene_i / scene_hv / scene_hvi | 同一估计结构，在粗细之间改变作用对象 |

输入为低光 RGB、未乘评测系数的粗图、二者的对数变化、暗像素和近截断像素比例。用 4×4 均值池化及共享逐点网络处理后，四个半图分别汇总。训练时让每个半图预测对侧的通道校正需求，检验偏差能否跨区域复用。主干仍看整图。对偏离中间两个投票均值的预测降低权重，最终只应用一组全图倍率，范围为 [2/3, 1.5]。投票一致性无法保证准确，需与单倍率及普通三通道头对比。

监督用未乘评测系数的粗图和训练参考图计算对数均方根之比，默认辅助权重 0.01，设 `--calibration-weight 0` 可关闭。推理无需 GT。训练目标与冻结观测的 `oracle_coarse` 使用不同输出尺度，不能直接比较倍率误差。

```bash
DATA=/data/Real_captured
OUT=./results/scene
export BG_SEED=2009891128
# 顺序训练五个对照，默认使用 Train、Val 两个独立目录
bash experiments/run_bg_scene.sh train real "$DATA" "$OUT" controls
# 对已存在的训练运行续训
bash experiments/run_bg_scene.sh resume real "$DATA" "$OUT" scene_rgb
# 用同一份 scene_rgb/best.pt 只改变倍率作用位置，默认在 Test 评估
for loc in rgb i hv hvi; do
  BG_APPLY="$loc" bash experiments/run_bg_scene.sh eval real "$DATA" "$OUT" scene_rgb --diagnostics
done
```

`BG_TRAIN`、`BG_VAL`、`BG_TEST` 可分别指定目录。没有独立验证集时请先从训练集按场景划分，避免用 Test 选轮。输出保存在 `OUT/real/seed_2009891128/bg_scene/组名`。支持 `real`、`v1`、`syn`。v1 默认使用 GT-mean，不宜仅凭该成绩评价公共曝光预测。`placement` 会分别训练四个位置，`BG_APPLY` 仅用于同权重评测。`--diagnostics` 记录倍率、投票和等效二阶权重，等效权重仅供观察，训练入口没有改动输入坐标。
