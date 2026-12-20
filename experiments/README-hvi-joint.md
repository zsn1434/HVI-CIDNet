# 九参数亮度与自适应曝光共享

`experiments.hvi_joint` 在原始 CIDNet 双分支和 LCA 上预测对数增益与颜色。**G3** 用同一个可学习空间算子拟合九参数、传播预测增益，并允许恢复损失经过 9×9 求解反传。五个实验组使用同一套主干、解码和监督。要单独评估原版 BG 的亮度替换，请比较 [bg 与 bg_quadratic](README-bg-quadratic.md)。两个系列的主干、训练划分和输出头有差异。

## 一键运行 LOLv2-Real

从仓库根目录运行。准备 `Train`、`Val`、`Test`，每个目录包含对应的 `Low/Normal` 或 `low/high` 图片。若只有 Train 和 Test，先按场景从 Train 留出独立的 Val 并从 Train 移除。训练只用 Train，按 Val 选轮，Test 留到最后。默认使用项目已有的 VGG 感知损失，需要相应权重。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/real/quadratic
export BG_SEED=1140625143
export OPENBLAS_NUM_THREADS=1

# 只测在原始 BG 中替换亮度的收益
bash experiments/run_quadratic_real.sh train "$DATA" "$OUT" bg
bash experiments/run_quadratic_real.sh train "$DATA" "$OUT" bg_quadratic

# 完整联合优化和最关键的截断梯度对照
bash experiments/run_quadratic_real.sh train "$DATA" "$OUT" g3
bash experiments/run_quadratic_real.sh train "$DATA" "$OUT" g2
```

每个命令单独运行，输出在 `$OUT/<组名>/seed_$BG_SEED/`。脚本沿用全图、batch 1、1500 轮、学习率 0.0001、每 10 轮验证、RGB 和固定参考 HVI 两个域的 VGG 损失、Real 内部系数 0.8、关闭 GT-mean。追加常规参数可改训练轮数等设置。用 `BG_SEED` 切换种子，用 `BG_PYTHON` 指定 Python 路径。每个模型和种子使用独立目录。

```bash
# 仅在对应组中断后续训，保持原设置
bash experiments/run_quadratic_real.sh resume "$DATA" "$OUT" g3

# 其余组
for group in g1 g4 g5; do
  bash experiments/run_quadratic_real.sh train "$DATA" "$OUT" "$group" || break
done

# 训练结束后，按 Val 选出的 best.pt 在 Test 上评测
bash experiments/run_quadratic_real.sh eval "$DATA" "$OUT" g3 --lpips
bash experiments/run_quadratic_real.sh eval "$DATA" "$OUT" bg_quadratic --lpips
```

无 AlexNet 权重时可去掉 `--lpips`。复核至少三个配对种子的差值与波动。原有 BG 若严格采用同一协议、数据和选轮规则，可复用其结果。不要拿曾经按测试集挑选的最佳 PSNR 当独立基线。

## G1–G5 的差别

| 组名 | 联合阶段如何获得 θ | 梯度路径与研究问题 |
|---|---|---|
| g1 | 固定训练前的 θ₀ | 只训练共享图和主干，作为共享基线 |
| g2 | 每步按当前图重新求解，停止求解梯度 | 相对 G1 衡量动态校准 |
| g3 | 每步可微求解 | 相对 G2 衡量通过九参数回传的额外贡献 |
| g4 | 支持集内将各图边权循环错位一张，再可微求解 | 只错配校准图，实际增强用正确图，检验空间对应性 |
| g5 | 以 θ₀ 为初值，直接优化九个参数 | 与 G3 比较解析校准和直接学习 |

全部组都保留预测增益的直接传播梯度。G2 与 G3 在参数相同时前向数值相同。G4 至少需要两张不同的校准图。G5 的目标增益停止梯度，九参数可通过输入、解码及预测路径学习。组间使用同一个 `--calibration-seed`，同一训练种子下保持初始化和数据顺序相同。

## 训练和推理

1. **固定校准样本。** 训练集随机排序，默认按种子 42 选 8 张图。每张图从 8 个候选裁剪中选有效中心最多的一个，默认大小为 128×128。有效像素需满足配对图的最大通道都在 4–250 的范围内，图校准还排除 K 跳内含无效像素的中心。跳过不合格样本。校准图整张从主干训练集中排除。每张按独立样本处理，若存在同一场景连拍，请预先整理避免跨集合泄漏。
2. **预热。** 在这些固定裁剪上用[原来的 8×8 分块拟合](README-hvi-quadratic.md)初始化全局 θ₀。默认前 10% 的轮次训练主干和共享图，冻结坐标。
3. **联合。** 共享网络输入固定参考 HVI，包含 MaxRGB 和以 k=0.2 计算的 HV。每个像素预测向右、向下的权重，反向复用，得到无向四邻域图。图不依赖待求 θ。G3 在每个更新步重算校准样本的图，从训练配对中求 θ。随后在另一批主干训练图上使用该 θ，图权重由这些图自身生成。
4. **微调。** 最后 10% 轮次固定共享图网络参数和最近一次求得的全局坐标，逐图边权仍依赖输入。只训练增强主干。默认 1500 轮对应 1–150、151–1350、1351–1500。可用 `--warmup-epochs` 和 `--finetune-epochs` 指定轮数，至少保留一轮联合训练。
5. **验证、保存和部署。** 联合阶段每轮的最后一次优化器更新后重算 θ，再验证和保存。检查点含 `fitted`、共享网络和主干，推理只需要低光输入。校准样本、GT 和校准求解都不进入推理。评测命令需要 GT 用于算指标。续训时核对校准文件名、裁剪位置和像素内容摘要。

## 计算细节

[图算子](exposure_graph.py)对每个输入使用同一种迭代。令图拉普拉斯为 $L=D-W$，用固定次数的 Richardson 迭代近似 $(I+\lambda L)^{-1}$。固定边权后该算子对 $q$ 线性，校准与推理使用相同的步数和强度。

$$
z_0=q,\qquad z_{t+1}=z_t+\frac{q-z_t-\lambda L z_t}{1+8\lambda},\qquad S q=z_K .
$$

默认 `--graph-steps 4 --graph-lambda 1`。每一步只按相邻差传播，最多经过 K 跳，不形成整图稠密矩阵。固定四步是局部近似，可能不足以覆盖大面积暗区，改变步数后校准和推理都要使用相同配置。

按 $u=x/\max(x)$ 构造 $u-1$ 的三个一次项、三个平方项、三个交叉项，顺序沿用 `experiments.hvi_quadratic.FEATURES`。亮度为 $J_\theta=M\exp(\phi^T\theta)$。对输入 X 与目标 Y 定义 $d=\log M(Y)-\log M(X)$，$A=\phi(Y)-\phi(X)$。把 $[d,A]$ 的十个通道一起传播，计算 $r=d-Sd$ 和 $U=A-SA$。

$$
(\langle U^T U\rangle + \rho I)\theta
= \rho\theta_0 - \langle U^T r\rangle .
$$

每张图的统计按有效中心数归一化，各图再等权平均。默认 `--ridge 1e-5`。用双精度 `torch.linalg.solve` 求 9×9 方程。若配对图只变化 RGB 等比例倍率，A 为零，解会回到 θ₀。上述求解针对无限幅的对数坐标。与原九参数实现一致，编码和解码的指数因子限制在 [1/4, 4]，限幅频繁时要检查校准集和正则强度。

主干亮度头产生受限对数增益 $a$，范围为 $\pm\log(256)$。颜色头独立预测归一化 RGB 方向 $\hat u$，其最大通道为 1。最终 RGB 由下式给出，并裁到 [0,1]。纯黑输入用 1/255 作为乘法起点。

$$
\hat Y=J_\theta(X)\exp(Sa)\hat u / \exp(\phi(\hat u)^T\theta).
$$

对原恢复损失额外加入两项。原始增益用有效像素上相对于停止梯度目标对数增益的 Smooth L1，默认 `--raw-weight 0.05`。共享强度用归一化迹与均匀边权 0.5 的参考值之间的差平方，默认 `--budget-weight 0.1`。两者使用同一个随机正负探针估计迹。该项约束整体共享程度，不能保证每处边权合理。

## 诊断和快速检查

`calibration.json` 保存 θ₀、固定样本、裁剪位置、有效中心数和校准摘要。`metrics.jsonl` 中的 `theta` 是当轮检查点使用的全局坐标。以下诊断来自训练批次，不用于选择最佳模型。

- `raw_gain_mae`、`shared_gain_mae` 分别表示共享前后对数增益的平均绝对误差。比较相同坐标下的差值，同时核对 Val 的 RGB 表现。
- `graph_trace` 记录给定图时的归一化迹估计，接近 1 时检查是否趋向恒等映射。`valid_fraction` 记录主干批次的有效像素比例，`input_scale_clipped` 记录输入亮度尺度限幅比例。
- `--diagnose-every 10` 在 G3、G4 联合阶段每 10 轮的第一批记录裁剪前的 `solve_grad_norm` 与 `direct_grad_norm`。前者来自九参数求解，后者来自其余路径。这项检查会增加峰值显存，设为 0 可关闭。
- 直接使用 `python -m experiments.hvi_joint train --help` 查看参数。跨数据集实验通过 Python 入口按[项目协议](README.md#当前-lol-训练与评测配置)切换。命令行默认组为 G3，直接运行会关闭额外梯度诊断。

以下 CPU 检查使用小图和 L1，验证三阶段训练链路，不能替代正式消融。

```bash
python -m experiments.hvi_joint train --group g3 \
  --train-dir "$DATA/Train" --val-dir "$DATA/Val" --out ./results/check_joint \
  --epochs 3 --warmup-epochs 1 --finetune-epochs 1 --diagnose-every 1 \
  --calibration-count 2 --calibration-crop 64 --crop 48 --batch-size 2 --workers 0 \
  --device cpu --perceptual-weight 0 --ssim-weight 0 --edge-weight 0 --eval-every 1
python -m unittest discover -s tests -p 'test_hvi_joint.py' -v
```
