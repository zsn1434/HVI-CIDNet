# BG 双尺度补光共享

入口为 `experiments.bg_exposure`。模型共 **2,481,248** 个参数，比原 BG 的 2,475,203 多 6,045。双尺度网络和三个传播强度共增加 124,773 个参数，移除分歧跳连的深层先验和门控共减去 118,728 个参数。

## 相较 BG 的改动

1. **逐图亮度坐标。** 从整图缩略图预测一个 β。输入 HVI、互补观测 A/B、原图横纵方向响应和最终 RGB 还原共用这个 β。
2. **双尺度编码传播。** 共享权重网络读取传播前的 I/HV 特征、A/B 的均值和差异、以及横纵方向响应。在半分辨率用 32 通道保留局部变化，在四分之一分辨率用 64 通道汇聚上下文，再将上下文回送到细尺度。两层分别为横向和纵向相邻位置预测补光共享权重。I 路在 `1/2` 小幅传播一步，在 `1/4` 结合原 BG 的共同边缘权重继续传播两步。HV 路的 `1/4` 更新仍使用共同边缘权重。`1/2` 跳连直接传递传播前的浅层特征，使用 CIDNet 原有的解码融合。
3. **粗细残差校正。** 粗头继续在 `1/2` 预测三通道 HVI 补偿。HV 用双线性插值，I 将普通双线性结果与共享权重重加权的结果混合。重加权同时考虑插值距离和候选邻居与当前位置之间的共享关系。细头在原分辨率读低光 HVI 和粗校正后的残差，再修正亮度和色度。

从随机初始化训练时，使用当前主干**粗细校正之前**的 HVI 亮度。用同一个 β 计算 GT 亮度，两者相减得到剩余补光量。生成标签时对主干初稿和 β 停止梯度。在两个尺度分别求局部均值。相邻区域的剩余补光量为 `r_p` 和 `r_q` 时，共享目标为 `exp(-abs(r_p-r_q)/τ)`，默认 `τ=0.05`。两个尺度的横纵共享权重使用二元交叉熵监督，默认损失权重为 `0.01`。最终输出使用 4×4 均值 I 的 Smooth L1 监督，默认损失权重为 `0.1`。

## LOLv2-Real 消融

每组从完整模型出发，只改变该行所述模块。所有组从随机初始化开始，使用相同的训练划分、基础损失、预算和种子。

### 整模块消融

| 组名 | 改动 | 保留的部分 |
|---|---|---|
| `full` | 完整模型 | 全部模块 |
| `no_heads` | 同时旁路 CRC、FRC 和粗头的上采样，直接用低光 HVI 加主干预测的残差出图 | 逐图 β、互补观测和编码传播 |
| `no_observations` | 整体旁路互补观测分支，停止计算 A/B、横纵方向线索、边权和共享权重，跳过相应的 1/2 与 1/4 传播及亲和监督。粗头使用普通双线性上采样 | 逐图 β、CIDNet 主干与普通跳连、粗细头 |
| `no_beta` | 旁路逐图 β 预测器，使用原版 HVI 正逆变换和 maxRGB 亮度。观测和亮度监督使用同一固定坐标 | 互补观测、双尺度传播和引导粗细校正 |

这四组适合放在消融主表。各组保留相同的参数布局，以便用同一种子初始化公共层。被旁路的模块在该变体的前向中不运行。整模块消融里只有 `no_observations` 跳过邻域亲和损失，因为该分支没有输出共享权重。

### 局部对照

| 组名 | 改动 | 检验内容 |
|---|---|---|
| `full` | 完整模型 | 完整流程的效果 |
| `fixed_max` | 固定 β=0，沿用 AY 的自适应正逆变换实现 | 在相同正逆变换代码路径下比较亮度坐标 |
| `shared_beta` | 全部图像共用一个可学习的 β | 根据图像内容逐图选择 β 的作用 |
| `mean_views` | 两份对角观测都替换成观测均值 `(A+B)/2`，保留横纵方向线索 | 在方向线索已提供的条件下，分开保留两份读数的作用 |
| `no_encoder_sharing` | 关闭 1/2 学习传播，1/4 使用原 BG 的共同边缘传播。共享权重和粗亮度引导上采样继续训练 | 补光共享关系用于编码的作用 |
| `bilinear` | 粗亮度图改用普通双线性上采样，保留粗头、编码传播和细头 | 共享权重引导粗补光分配的作用 |
| `coarse_only` | 保留粗头及其引导上采样，关闭全分辨率细头 | 细校正的作用 |
| `fine_only`（可选） | 跳过粗头，细头直接读取原始 HVI 和主干初稿残差 | 粗校正的作用 |

从仓库根目录运行。将 `REAL` 指向含有 `Train`、`Val`、`Test` 的 LOLv2-Real 目录。划分内支持配对的 `Low/Normal` 或 `low/high`。默认预算为 1500 轮、400×400 裁剪、batch 8、学习率 1e−4、种子 42，每 10 轮验证一次。指定下列四个组名可运行整模块主表。

```bash
REAL=./datasets/LOLv2/Real_captured
OUT=./results/real_current/bg_exposure_ablation

bash experiments/run_bg_exposure_real_ablation.sh train "$REAL" "$OUT" full no_heads no_observations no_beta
bash experiments/run_bg_exposure_real_ablation.sh eval "$REAL" "$OUT" full no_heads no_observations no_beta
```

省略组名时，脚本执行原有的七组局部对照，包括完整组。已有同配方的 `full` checkpoint 时，可单独训练新增的三个组。按组续训或补充其他局部对照的用法如下。

```bash
bash experiments/run_bg_exposure_real_ablation.sh train "$REAL" "$OUT" fine_only
bash experiments/run_bg_exposure_real_ablation.sh resume "$REAL" "$OUT" bilinear
bash experiments/run_bg_exposure_real_ablation.sh eval "$REAL" "$OUT" full bilinear fine_only
```

验证集 PSNR 决定 `best.pt`，`latest.pt` 用于续训。Test 统一使用 `lolv2-real` 的内部 `α=0.8`，关闭 GT-Mean，报告 PSNR、SSIM 和 LPIPS。可设置 `BG_SEED` 重复整组实验，每颗种子使用独立输出目录。脚本还接受 `BG_PYTHON`、`BG_CROP`、`BG_BATCH_SIZE`、`BG_EPOCHS`、`BG_EVAL_EVERY` 和 `BG_WORKERS`。续训使用该组原来的设置。

直接调用 `python -m experiments.bg_exposure train` 时，用 `--ablation <组名>` 选择变体。完整组省略该选项。评测从 checkpoint 读取组别。

## 原有 BG 参考训练

`--teacher-bg /path/to/bg/best.pt` 可用于已有的参考训练。该参数使用冻结 BG 生成共享标签，并加载可匹配的权重作为初始化。参考训练默认区域均值损失为 0。续训沿用同一个参考文件及原训练参数，训练器通过 SHA-256 核对参考文件。`--preclamp-i-weight` 控制额外的逐像素截断前 I 损失，默认关闭。
