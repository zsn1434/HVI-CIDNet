# V4 的四组全网训练实验

这四组都从 [BG Dual Structure V4](README-bg-dual-structure.md) 出发，分别检验 HV 注意力如何读取亮度、场景偏色如何校正，以及两者能否叠加。训练和推理只需要单张低光 RGB 作为模型输入。训练沿用配对正常光图作为重建目标，无需额外标注、检索库或离线拟合。

| 组名 | 六个 HV_LCA | 粗校正与细校正之间 | 新增参数 | 总参数 |
|---|---|---|---:|---:|
| [原 V4](run_bg_dual_structure.sh) | 原始注意力 | 无 | 0 | 2,269,304 |
| `hv` | 交错采样辅助注意力 | 无 | 504 | 2,269,808 |
| `color` | 原始注意力 | 场景校色 | 259 | 2,269,563 |
| `color_hv` | 与 hv 相同 | 与 color 相同 | 763 | 2,270,067 |
| `frequency` | 高频辅助注意力 | 无 | 504 | 2,269,808 |

四组均保留二阶加权亮度 I₂、V4 对亮度标量的局部调整、I 和 HV 首层特征补偿、原有跳连及粗细校正。所有 I_LCA 保持原结构，I_LCA5 仍旁路。原校正头的低光 HVI 直连槽仍为零。校色组单独使用输入 I₂。四组均不叠加 [own 或 A_max](README-bg-v4-chroma.md)。

## 快速启动

在仓库根目录运行，沿用 V4 的 Python 环境。以下命令依次启动四组 LOLv2-Real 从零训练。先修改数据路径。若有单独的验证集，放入数据根目录的 Val 或设置 BG_VAL。

```bash
set -e
RUN=experiments/run_bg_v4_routes.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/v4_routes
export BG_SEED=1140625143

for group in hv color color_hv frequency; do
  bash "$RUN" "$group" train real "$DATA" "$OUT" --lpips
done
```

只跑一组可以直接执行单条命令。以下示例覆盖第二个 Real 种子、LOLv1 与 Synthetic。

```bash
RUN=experiments/run_bg_v4_routes.sh
OUT=./results/v4_routes
BG_SEED=2009891128 bash "$RUN" hv train real /data/LOLv2/Real_captured "$OUT" --lpips
BG_SEED=1140625143 bash "$RUN" color train v1 /data/LOLv1 "$OUT" --lpips
BG_SEED=1140625143 bash "$RUN" frequency train syn /data/LOLv2/Synthetic "$OUT" --lpips
```

输出目录是 `OUT/<数据集>/seed_<种子>/bg_v4_routes/<组名>/`，每组独立保存 config.json、metrics.jsonl 和 latest.pt。验证 PSNR 刷新时另存 best.pt。首次训练请使用空的组目录。

**没有 Val 时仍可训练，只保存 latest.pt。** 启动器不会自动用 Test 或 eval15 挑选轮次。使用测试集选轮或从按测试集选轮的权重初始化，都会影响独立评测。

## 数据与训练设置

- LOLv2 使用 Train、Val、Test，各划分内为 Low 和 Normal，或 low 和 high。LOLv1 也识别 our485 和 eval15。BG_TRAIN、BG_VAL、BG_TEST 可分别指定三个配对目录。BG_PYTHON 可指定 Python 解释器。
- 四组默认全网训练，一次完成。Adam 初始学习率 0.0001，余弦退火。沿用 V4 的 RGB 和 HVI 双域目标，不添加额外校色损失。Real 只用权重 0.01 的 VGG19 感知损失，v1 和 syn 还使用 L1、SSIM 和边缘损失。
- 首次启用感知损失需准备 VGG19 权重。可选的 `--lpips` 仅用于评测，需安装 lpips 并准备 AlexNet 权重。若在 Real 上临时关闭感知损失，请同时指定有效的重建损失，例如 `--perceptual-weight 0 --l1-weight 1`。

| 数据集参数 | 轮数 | 裁剪与 batch | 验证间隔 | 评测 |
|---|---:|---|---:|---|
| real | 1500 | 整图，1 | 每轮 | lolv2-real，输出乘 0.8 |
| v1 | 1500 | 256，8 | 每 10 轮 | lolv1，饱和度门及 GT-mean |
| syn | 500 | 整图，1 | 每 10 轮 | plain |

整图训练与评测由公共训练器补齐到 8 的倍数，评测再裁回原尺寸。使用裁剪训练时，场景统计覆盖当前裁剪。整图推理时覆盖当前整图。改变裁剪尺寸会改变注意力和颜色统计的上下文。

## 加载 V4 或 i2_no_obs 权重

给四组相同的起点时，选用同一数据集的同一份完整 V4 checkpoint。初始化只读取模型参数，优化器和学习率计划重新开始。新注意力系数和校色头最后一层从零开始，首次输出与对应的原模型一致。

```bash
set -e
RUN=experiments/run_bg_v4_routes.sh
DATA=/data/LOLv2/Real_captured
export BG_SEED=1140625143
V4=./results/v4/real/seed_${BG_SEED}/bg_dual_structure/best.pt
for group in hv color color_hv frequency; do
  bash "$RUN" "$group" train real "$DATA" ./results/v4_warm --init-v4 "$V4" --lpips
done
```

也可以直接从仓库的 Real i2_no_obs 启动。此时 V4 的两个入口补偿头也从零输出开始。

```bash
BG_SEED=2009891128 bash experiments/run_bg_v4_routes.sh color_hv train real \
  /data/LOLv2/Real_captured ./results/v4_from_no_obs \
  --init-i2-no-obs weights/real_bg_hue_i2_no_obs_2009891128/best.pt --lpips
```

两种初始化参数只能在新训练时二选一。`--init-v4` 接受 bg_dual_structure 的完整 best.pt 或 latest.pt。单独的短训头、旧的 bg_local、own、A_max 和四组之间的权重不可混用。

## 续训与评测

```bash
RUN=experiments/run_bg_v4_routes.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/v4_routes
export BG_SEED=1140625143
bash "$RUN" color_hv resume real "$DATA" "$OUT" --lpips
bash "$RUN" color_hv eval real "$DATA" "$OUT" --lpips
```

续训读取本组 latest.pt，保持原路径、总轮数、种子及训练超参数，去掉初始化参数。评测优先读取 best.pt，缺失时回退到 latest.pt。若要指定独立权重文件，可直接使用 Python 入口，组名会从 checkpoint 恢复。此时请自行指定数据集协议。

```bash
python -m experiments.bg_v4_routes eval --eval-protocol lolv2-real \
  --val-dir /data/LOLv2/Real_captured/Test \
  --checkpoint ./results/v4_routes/real/seed_1140625143/bg_v4_routes/hv/latest.pt --lpips
```

## 各组具体做法

### hv 只改颜色分支的跨分支注意力

HV_LCA1 到 HV_LCA6 使用同样的辅助路径。查询 Q 来自 HV，键 K 和值 V 来自 I。原始 LCA 仍按全部位置估计通道关联。辅助路径把 2×2 内的两条对角线各自取平均，交叉计算两组 Q 与 K 的相似度，取平均再做 softmax。奇数尺寸复制最后一行或一列。两条路径都读取原分辨率的 V。

每层以辅助输出与原输出之差为更新量。按每张图的均方根幅度对齐到原输出，缩放上限为 30。每个输出通道学习一个零初始化的系数，经 0.35 × tanh 限幅。仅幅度统计停止梯度，两条注意力路径共用可训练投影。该组借鉴 [TPCNet 的交错采样](https://github.com/2020shijingyi/TPCNet/blob/14ef5614acff529cc354c46a8b18c4abae55ae4f/arch/TPCNet_arch.py#L184-L232)，保留 V4 自己的特征和解码方式。

### color 在粗校正之后估计场景偏色

1. 粗头先更新 I 和 HV。关闭评测增益，把粗结果临时解码为 RGB。对粗 RGB 和低光输入 I₂ 各做 5×5 平滑。
2. 从粗 RGB 分别计算整图、近灰、偏暗和偏亮位置的加权均色。近灰权重偏向低饱和像素，抑制近黑和接近饱和的码值。暗区权重为 `d = 1 / (1 + 255 × I₂ / 10)`，亮区取 `1 − d`。某类权重总和不足一个像素时使用整图均色。
3. 四个均色各取三通道对数并减去通道均值，得到 12 个数。12→16→3 的两层感知机预测每图共享的三个通道对数增益。去除公共分量后，单通道绝对值上限为 0.05。各位置乘以 `(1 + d) / mean(1 + d)`，暗处增强校色力度。
4. 取施加通道增益前后的单位半径 HV 之差，乘回粗亮度的收缩半径，加到粗 HV。原细头读取校准后的粗结果，继续预测两个色度残差。整个过程保持粗 I 坐标，最终 RGB 解码、限幅和评测增益仍可能改变测得的亮度。

### color_hv 联合训练

先用 hv 的六个注意力模块恢复主干特征，再用 color 的校色头修正粗结果。两部分同时训练。和 hv 对比可测增加校色头的收益，和 color 对比可测改变 HV 注意力的收益。

### frequency 用局部反差辅助注意力

保留完整的原 LCA。辅助路径分别从 Q、K 减去各自的 5×5 局部均值，只按剩余的局部变化计算第二套关联。V 保持完整。该组与 hv 的投影、融合方式和新增参数量相同，使用空间高通代替交错采样，不增加场景校色头。

## 复核与比较

四组是完整训练实现。前期冻结主干的短训和 RGB 输出校准只用于筛选机制。当时的 HV 单支结果来自双支短训后关闭 I 侧的新增量，本次从训练开始就只在 HV 侧加辅助路径。前期校色在 8 位最终 RGB 上按 MaxRGB 调强度，本次在细校正前按输入 I₂ 调强度，全网联合学习。请按同一数据划分、种子、预算和评测协议与原 V4 比较。

[模型](bg_v4_routes.py) · [训练脚本](run_bg_v4_routes.sh) · [公共初始化与粗校正](bg_v4_common.py) · [模型测试](../tests/test_bg_v4_routes.py) · [启动测试](../tests/test_run_bg_v4_routes.py)

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p '*v4*.py' -v
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p '*dual_structure.py' -v
```
