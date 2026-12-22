# BG Local 的五组逐像素 β 实验

五组共用 [BG Local joint](README-bg-local.md) 的双分支主干、LCA、粗校正和局部亮度分配。实验只改变 β 的来源和相关的训练监督。推理时只需单张低光图。

## 一次启动五组

在仓库根目录、原 BG Local 环境中运行。下面以只有 Train 和 Test 的 LOLv2-Real 为例。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_beta
python -m experiments.run_bg_beta train real "$DATA" "$OUT" --holdout 30 -- --lpips
```

五组按表中顺序在单卡上串行执行。默认种子为 `1140625143`。若已有独立的 `Val`，去掉 `--holdout 30`。使用 `--dry-run` 可先打印命令。启动器选项写在单独的 `--` 前，训练器选项写在后面。

| 组名 | β 从哪里来 | 要验证的问题 |
| --- | --- | --- |
| `pixel` | 输入亮度与红、蓝通道占比。沿用原训练损失 | 仅靠增强任务能否学到有用的局部 β？ |
| `gray` | 同 pixel，训练中用近灰像素估计整图的曝光变化 | 引入曝光参照后，彩色区域的亮度恢复能否改善？ |
| `context` | 保留 gray 的监督。查表输入换成相对邻域明暗、中心和邻域各自的亮度坐标差 | 周围像素能否提供单个像素没有的线索？ |
| `hybrid` | 保留 gray 的监督。原版整图 β 预测头提供全局偏置，逐像素查表给出修正 | 同一颜色在不同场景下是否需要不同的 β？ |
| `multi` | 在 gray 基础上增加第二张训练视图，约束两张图经曝光校准后的亮度误差接近 | 相同场景的不同曝光能否帮助学习 β？ |

**如何比较**　先比较 pixel 和原版，再用 gray 对照 pixel。其余三组均与 gray 比较。context 替换了查表输入，不能单独归因于增加邻域。multi 同时使用第二视图的灰点监督和一致性损失，设 `--pair-weight 0` 可单独测第二视图。改损失或配置时请换输出目录。

## 数据和验证

- 每个划分使用 `Low/Normal` 或 `low/high` 配对目录。训练默认读取 `DATA/Train`、`DATA/Val`，独立评测读取 `DATA/Test`。LOLv1 支持 `our485` 和 `eval15`。可分别设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 指向其他目录。
- `--holdout 30` 从训练集留出 30 张不同的正常曝光参考图及其对应的全部输入。按解码后的 RGB 内容分组，按哈希固定排序，所有方案和种子共用同一划分。图像重编码或错位后可能无法识别为同一场景。若有官方场景划分，优先用已有 Val。
- 划分以符号链接和清单保存在 `OUT/real/split`，不改动原数据。需要支持符号链接且有超过 30 个参考图组，样本较少可调低留出数量。训练时不读取 Test 作为验证集。曾在 Test 挑选最佳轮次的结果需在新划分上重新建立对照。
- 默认每 10 轮和最后一轮评估一次，学习率为 0.0001。沿用配对训练器的 VGG19 权重。加 `--lpips` 会加载 AlexNet LPIPS，首次运行请准备相应的权重。

| 数据集选项 | 默认训练 | 评测协议 |
| --- | --- | --- |
| `real` | 全图，batch 1，1500 轮。RGB 和 HVI 使用感知损失，保留 BG Local 的校正损失 | lolv2-real，内部增益 0.8 |
| `v1` | 裁剪 256，batch 8，1500 轮 | lolv1，含 GT-mean，使用参考图均值调整评测输出 |
| `syn` | 全图，batch 1，500 轮 | plain |

如需额外跑原版逐图 β 基线和第二颗种子，从下面这条命令开始。它会执行 6 组 × 2 个种子。

```bash
python -m experiments.run_bg_beta train real "$DATA" "$OUT" --holdout 30 \
  --schemes baseline pixel gray context hybrid multi --seeds 1140625143 2009891128 -- --lpips
```

可在 `--` 后加 `--device cuda:0 --workers 4`。快速检查数据和运行环境时，建议另用临时输出目录，传入 `--epochs 1 --workers 0 --perceptual-weight 0 --l1-weight 1`，省去 `--lpips`。Real 预设关闭 L1、SSIM 和 Edge，关闭感知损失时须显式启用重建项。

## 训练机制与适用范围

**连续取值**　保留 $I_\beta=M^{1-\beta} I_2^\beta$，其中 $M$ 是 MaxRGB，$I_2$ 是 RGB 加权均方根。8×8×8 的表对应三种输入特征的取值，共 512 个可训练数。每个像素通过三线性插值得到 β 的偏移，和初始偏置相加后经过 sigmoid。特征维度与图像分块无关。只有原版解码器保留 2×2 块内重分配。编码、目标亮度和解码共用输入预测的 β 图。

**近灰参照**　灰色像素的两种亮度相等。训练时从配对的 64×64 缩略图中，优先使用近灰、未饱和的位置，拟合低光到正常曝光的对数亮度直线。彩色像素按这条直线校准后，与固定的正常图亮度比较，误差反传给 β 预测器。缺少足够灰点或明暗变化时跳过该项。这个假设在多光源、局部色调映射或配准误差明显时可能失效。

默认 `--gray-weight 0.05 --gray-ref mid`。mid 在对数域固定取两个亮度端点的均值，也可选 `max` 或 `y` 检验对参考定义的敏感性。固定参考仅用于新增的辅助损失。原 BG Local 的校正监督仍使用停止梯度后的 β。context 采用逐像素滑动的高斯邻域，标准差为 2 像素，计算 β 时才用平滑结果。

**第二视图**　multi 默认 `--pair-weight 0.05 --exposure-source auto`。只在训练集中寻找正常图 RGB 完全相同、低光图内容不同的配对，要求视图像素对齐。没有配对时将 8 位低光像素值减半取整，构造更暗的输入。该操作无法模拟真实相机噪声或保证曝光档位。若全部回退，只能将此组解释为合成变暗一致性实验。选 `real` 会在有输入缺少配对时停止，选 `synthetic` 会统一使用合成视图。第二视图只经过 β 预测器。

**初始化**　五组默认从零训练，查表偏移初始化为 0。hybrid 沿用原版逐图预测头。其余组使用固定初始偏置 −2，冻结并跳过逐图预测头。训练新组时可在 `--` 后加 `--init-bg-local /path/to/best.pt` 复用原版 joint 权重。仅 hybrid 会继承其逐图 β 预测。启动器不会把此参数传给 baseline，公平对照建议全组从零训练。

## 续训、评测与诊断

再次执行相同训练命令会从各自的 `latest.pt` 续训。保持总轮数、输入路径、种子和参数不变。每组写入 `OUT/real/组名/seed_种子/`。若首次运行在保存第一轮前中断，请检查失败原因并改用新的输出目录。

```bash
# 随时刷新验证集汇总
python -m experiments.run_bg_beta summary real "$DATA" "$OUT"
# 训练结束后，用各组验证集 PSNR 最优的 best.pt 独立评测 Test
python -m experiments.run_bg_beta eval real "$DATA" "$OUT" -- --lpips
```

若训练时指定了 `--seeds`、`--schemes`，汇总与评测时也请传入同样的选项。每次写入的 `summary.csv` 和 `test.csv` 只包含本次选择的组别与种子。验证集的 SSIM、LPIPS 和诊断数据来自同一个最佳 PSNR 轮次。完整逐轮记录在 `metrics.jsonl`。

- `beta_mean` 和 `beta_spatial_std` 是训练过程中 β 的均值和图内标准差。后者长期接近零说明局部取值几乎没有分开。
- `gray_fit_rate` 是可拟合近灰参照的主视图比例。`pair_valid_fraction` 是两张图同时有有效监督的像素占比。`real_pair_fraction` 是找到不同低光输入、相同参考图的样本占比，不验证曝光元数据。未启用的辅助项记为 0。
- 可用下列命令读取验证集每张图的 β 范围，检查原有局部校正前后、块内和跨块的误差。若使用已有 Val，请替换 `--val-dir`。诊断 JSON 不覆盖已有文件。

```bash
python -m experiments.bg_local_analysis --val-dir "$OUT/real/split/Val" \
  --checkpoint "$OUT/real/gray/seed_1140625143/best.pt" --eval-protocol lolv2-real \
  --out "$OUT/real/gray-diagnostics.json"
```
