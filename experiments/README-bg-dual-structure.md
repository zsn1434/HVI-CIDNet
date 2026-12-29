# BG Dual Structure V4 全量版

在 [BG Hue 的 i2_no_obs](README-bg-hue.md) 上，同时调整 I 分支输入的亮度标量、I 首层特征和 HV 首层特征。三条路径一起训练，只有一个模型入口。默认从零训练，也可加载同一数据集的 `i2_no_obs` 权重做全网微调。

## 从零训练

从仓库根目录运行。每条命令启动一次训练。将示例中的数据路径改为本机路径。相同的输出根目录会按数据集和种子分开保存。

```bash
RUN=experiments/run_bg_dual_structure.sh
OUT=./results/v4
DATA=/data/LOLv2/Real_captured

BG_SEED=1140625143 bash "$RUN" train real "$DATA" "$OUT" --lpips
BG_SEED=2009891128 bash "$RUN" train real "$DATA" "$OUT" --lpips
BG_SEED=1140625143 bash "$RUN" train v1 /data/LOLv1 "$OUT" --lpips
BG_SEED=1140625143 bash "$RUN" train syn /data/LOLv2/Synthetic "$OUT" --lpips
```

数据根目录下可放 `Train/`、`Val/`、`Test/`，每个划分包含 `Low/Normal` 或 `low/high` 两个配对目录。LOLv1 也支持 `our485/`、`eval15/`。可用 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 分别指定路径。默认种子为 1140625143，默认解释器为 `python`，可用 `BG_PYTHON` 覆盖。

**没有 Val 时仍可训练，只保存 latest.pt。** 若要按 PSNR 选出 best.pt，请单独提供验证集。启动器不会自动用 Test 或 eval15 选轮次。若手动让验证与测试重叠，分数会含有选轮偏差。只在测试集上选出过的旧权重也会继承这个问题。

| 数据集 | 轮数 | 裁剪 / batch | 验证间隔 | 评测协议 |
|---|---:|---|---:|---|
| real | 1500 | 整图 / 1 | 1 | lolv2-real，输出乘 0.8 |
| v1 | 1500 | 256 / 8 | 10 | lolv1，开启 GT-mean |
| syn | 500 | 整图 / 1 | 10 | plain |

沿用 BG Hue 的 Adam、余弦退火和 RGB、HVI 双域训练目标，初始学习率为 0.0001。Real 只使用权重 0.01 的 VGG 感知损失。v1 和 syn 同时使用 L1、SSIM 与边缘损失。首次运行可能需要下载 VGG19，`--lpips` 另需安装 lpips 并准备 AlexNet 权重。LPIPS 仅用于评测。额外选项如 `--epochs`、`--lr`、`--eval-every`、`--workers` 可直接追加。

## 加载旧权重及断点续训

加载仓库里的 Real 权重时单独指定输出目录，避免与从零训练混用。只导入模型参数，优化器和学习率计划重新开始。新模块的输出层初始化为零，首次前向与原模型一致。没有冻结阶段。

```bash
RUN=experiments/run_bg_dual_structure.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/v4_finetune
export BG_SEED=2009891128

bash "$RUN" train real "$DATA" "$OUT" --lpips \
  --init-i2-no-obs weights/real_bg_hue_i2_no_obs_2009891128/best.pt
```

中断后使用原来的数据路径、种子、输出目录和训练配置。续训由 `latest.pt` 恢复模型、优化器和学习率计划，无需再指定旧权重。

```bash
bash "$RUN" resume real "$DATA" "$OUT" --lpips
bash "$RUN" eval real "$DATA" "$OUT" --lpips
```

结果目录为 `OUT/<数据集>/seed_<种子>/bg_dual_structure/`。训练配置在 `config.json`，逐轮日志在 `metrics.jsonl`。评测优先使用 `best.pt`，没有验证集或尚未验证时使用 `latest.pt`。比较历史结果时需对齐初始化方式、数据划分、评测协议和选轮频率。

## 网络如何使用颜色结构

原始 HVI 中，色相、饱和度相同的两个像素也可能因为明暗不同而具有不同的 HV 长度。V4 同时提供原始 HV 变化和补偿过收缩影响的 HV 变化，让网络在输入端区分这两种情况。

1. **计算局部变化。** 使用加权二阶亮度 `I₂ = sqrt(0.299 R² + 0.587 G² + 0.114 B²)` 和已有的 HVI 编解码。亮度侧提取对数亮度、两种尺度的局部反差、两个方向的梯度幅度和局部标准差，共 6 通道。颜色侧分别计算原始和补偿后的 3×3、9×9 邻域差及两个方向的变化，各 6 通道。
2. **调整亮度标量。** 亮度与原始 HV 的 12 通道输入预测一张调整图。用 I₂ 加权去除该图的空间均值，再乘 `0.12 × I₂` 加回 I₂，限幅到 [0, 1] 后送进 `IE_block0`。限幅前的增量在每张图内求和近似为零。HVI 初稿残差和逆变换继续使用原来的坐标。
3. **补充两个分支的特征。** 另一组共享卷积读取全部 18 个通道，输出 72 通道。前 36 通道调整 `IE_block0` 输出，后 36 通道调整 `HVE_block0` 输出。两组增量分别以 I₂ 和 HVI 均方根限制幅度，按首层卷积核范数缩放，再进入编码主路和全分辨率跳连。

对位置 i、j，记 `q = HV`、`r = radius(I₂)`。补偿差为 `qᵢ rⱼ − qⱼ rᵢ`。若 `q = r u`，补偿差可写为 `rᵢ rⱼ (uᵢ − uⱼ)`。两点颜色相同时该项为零，也避免了在极暗区域除以小半径。极暗区域的真实色差也可能被削弱，因此同时保留原始 HV 特征。代码对两类颜色图共用输入缩放，补偿图额外固定乘 2，近似之前短训中约 2.1 的通道尺度。无需另跑标定。

两个预测头均为两层 3×3 卷积配 SiLU，最后通过 1×1 卷积和 tanh 输出调整量。V4 共 2,269,304 个参数，较 `i2_no_obs` 增加 7,329 个。现有 LCA、I_LCA5 旁路及末端校正保持不变。粗校正只读取主干初稿，调整 I 和 HV。细校正只读取粗结果，调整 HV。两级校正均不直连原始 HVI。

## 本地检查

```bash
python -m unittest discover -s tests -p '*dual_structure.py' -v
```

检查旧权重兼容性、纯亮度变化的补偿响应、黑色输入、三条路径的反向传播、两个跳连及启动器参数。实际增益需以完整训练结果为准。
