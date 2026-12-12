# BG 编解码共享传播

`experiments.bg_exposure_symmetric` 是独立实验入口。编码和解码在 1/2、1/4 尺度各做一步传播，使用同一套更新算子及对应尺度的同一组权重。

- 两个尺度都更新 I 和 HV。I 使用学习到的补光权重与共同边缘权重的混合，HV 使用共同边缘权重。
- 编码在下采样前更新。解码在同尺度跳连融合及原有 LCA 之后更新。编解码各有一个可学习的传播强度，分别以 0.119 和 0.047 初始化。
- 粗亮度上采样继续使用半分辨率学习权重。β、普通跳连、粗细头和训练损失沿用 BG Exposure。两个尺度的传播直接作用于各自的 I/HV 特征，替代原 1/4 传播中的联合特征投影。

## 参数量与计算量

计算 batch 1 的 RGB 到 RGB 推理。参数量统计全部模型参数。GMAC 来自原仓库同款 THOP，采用十进制 G。GFLOPs 来自 PyTorch CPU profiler 的 `with_flops=True`，涵盖其支持的卷积、矩阵乘及部分逐元素运算。两种统计都只覆盖各自支持的算子。

| 模型 | 参数量 | 256×256 GMAC | 256×256 GFLOPs | 400×400 GMAC | 400×400 GFLOPs |
|---|---:|---:|---:|---:|---:|
| BG Exposure | 2,481,248 | 14.531 | 29.198 | 35.450 | 71.234 |
| BG 编解码共享传播 | 2,400,609 | 14.153 | 28.448 | 34.529 | 69.402 |

THOP 的 GMAC 不统计直接调用的扩散和混合运算。单独按逐元素加减乘计数，新版相较其 `--encoder-only` 对照增加约 0.021 GFLOPs（256×256）和 0.052 GFLOPs（400×400）的解码传播与混合开销。两组参数量相同，关闭时解码强度参数旁路。

## LOLv2-Real

消融主表包括完整模型和三组整模块消融。各组使用相同数据划分、基础损失和训练预算，从随机初始化开始。

| 组名 | 改动 |
|---|---|
| `full` | 完整对称模型 |
| `no_observations` | 旁路整条互补观测分支以及 1/2、1/4 的编解码传播。粗细头继续运行，粗亮度改用双线性上采样。由于共享权重已移除，本组同时跳过亲和监督。 |
| `no_beta` | 跳过逐图 β 预测，恢复原版 HVI 正逆变换。观测和亮度监督采用固定 maxRGB 亮度。 |
| `no_heads` | 同时旁路粗细校正头和粗头上采样，把主干残差直接加回输入 HVI。 |

在仓库根目录运行，将 `REAL` 指向含 `Train`、`Val`、`Test` 的 LOLv2-Real 目录。各划分接受 `Low/Normal` 或 `low/high`。脚本默认跑上述四组，采用 400×400 裁剪、batch 8、1500 轮、学习率 1e−4 和种子 42。

```bash
REAL=./datasets/LOLv2/Real_captured
OUT=./results/real_current/bg_exposure_symmetric_ablation

bash experiments/run_bg_exposure_symmetric_real_ablation.sh train "$REAL" "$OUT"
bash experiments/run_bg_exposure_symmetric_real_ablation.sh eval "$REAL" "$OUT"

# 也可以指定组名来训练或续训。
bash experiments/run_bg_exposure_symmetric_real_ablation.sh resume "$REAL" "$OUT" no_beta
```

按验证集 PSNR 选择 `best.pt`，在 Test 集统一报告 PSNR、SSIM 和 LPIPS。`lolv2-real` 使用内部 `α=0.8`，关闭 GT-Mean 和每张图的额外增益。可用 `BG_PYTHON`、`BG_SEED` 等环境变量选择解释器和种子。续训沿用该次训练的设置。

直接用 `python -m experiments.bg_exposure_symmetric train` 时，可以通过 `--ablation <组名>` 选择消融。完整组省略该参数。旧的 `--encoder-only` 仍可独立检查解码更新，评测从 checkpoint 读取所用开关。

## 字体边界可视化

[字体边界推理对照](../examples/text-boundary/README.md)提供 17 组实验输入、参考图和原版 CIDNet 输出。用完整组 checkpoint 可生成同坐标的三联对比图。
