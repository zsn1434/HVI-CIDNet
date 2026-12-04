# BG 双尺度补光共享

入口为 `experiments.bg_exposure`。模型共 **2,481,248** 个参数，比原 BG 的 2,475,203 多 6,045。双尺度网络和三个传播强度共增加 124,773 个参数，移除分歧跳连的深层先验和门控共减去 118,728 个参数。

## 相较 BG 的改动

1. **逐图亮度坐标。** 从整图缩略图预测一个 β。输入 HVI、互补观测 A/B、原图横纵方向响应和最终 RGB 还原共用这个 β。
2. **双尺度编码传播。** 共享权重网络读取传播前的 I/HV 特征、A/B 的均值和差异、以及横纵方向响应。在半分辨率用 32 通道保留局部变化，在四分之一分辨率用 64 通道汇聚上下文，再将上下文回送到细尺度。两层分别为横向和纵向相邻位置预测补光共享权重。I 路在 `1/2` 小幅传播一步，在 `1/4` 结合原 BG 的共同边缘权重继续传播两步。HV 路的 `1/4` 更新仍使用共同边缘权重。`1/2` 跳连直接传递传播前的浅层特征，使用 CIDNet 原有的解码融合。
3. **粗细残差校正。** 粗头继续在 `1/2` 预测三通道 HVI 补偿。HV 用双线性插值，I 将普通双线性结果与共享权重重加权的结果混合。重加权同时考虑插值距离和候选邻居与当前位置之间的共享关系。细头在原分辨率读低光 HVI 和粗校正后的残差，再修正亮度和色度。

训练时，冻结原 BG 并取它**粗细头之前**的 HVI 亮度。用参考 BG 的同一个逐图 β 计算 GT 亮度，两者相减得到剩余补光量。在两个尺度分别求局部均值。相邻区域剩余补光量为 `r_p` 和 `r_q` 时，共享目标为 `exp(-abs(r_p-r_q)/τ)`，默认 `τ=0.05`。用软标签对两个尺度的横纵共享权重做二元交叉熵监督，默认权重 `0.01`。验证、测试和部署只加载新模型 checkpoint。

## LOLv2-Real 训练与评测

从仓库根目录运行。`BG_REFERENCE` 指向与你的数据集对应、由 `experiments.bg` 训练产生的 `best.pt` 或 `latest.pt`。它提供冻结参考，也默认用于初始化新模型中能匹配的参数。两种数据目录命名均可使用，即 `Low/Normal` 或 `low/high`。

```bash
REAL=./datasets/LOLv2/Real_captured
BG_REFERENCE=./results/real_current/bg/best.pt
OUT=./results/real_current/bg_exposure

python -m experiments.bg_exposure train \
  --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "$OUT" \
  --teacher-bg "$BG_REFERENCE" --epochs 150 --eval-every 10 --seed 42 \
  --crop 400 --batch-size 8 --lr 0.0001 \
  --l1-weight 0 --ssim-weight 0 --edge-weight 0 \
  --hvi-weight 1 --perceptual-weight 0.01 --eval-protocol lolv2-real

python -m experiments.bg_exposure eval \
  --checkpoint "$OUT/best.pt" --val-dir "$REAL/Test" \
  --eval-protocol lolv2-real --lpips
```

150 轮是从已有 BG 热启动的示例预算。Val PSNR 决定 `best.pt`，`latest.pt` 用于续训。续训时在原训练命令加 `--resume` 并传入同一份参考权重；训练器会对照参考文件的 SHA-256。`lolv2-real` 在验证和测试中应用内部 `α=0.8`，上面的命令关闭 GT-Mean。`--preclamp-i-weight` 保留亮度截断前的 Smooth L1 监督选项，默认关闭。

迁移到 LOLv1 或 LOLv2-Syn 时，将冻结参考换成相应数据集的 BG checkpoint，并使用[各数据集原有训练与评测配置](README.md#当前-lol-训练与评测配置)。
