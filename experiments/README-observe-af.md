# AF-wide 分阶段观测实验

这份指南用已训练的权重回答两个问题：独立 CIDNet 留下的 RGB 误差是否在局部区域聚集？在 AF-wide 的同一次前向中，粗校正与细校正各减少了多少整图、区域和块内误差？脚本输出逐图 CSV，可同时计算 PSNR、SSIM 和 LPIPS。[观测脚本](observe_af.py) · [研究假设、竞争解释与后续训练对照](AF-wide观测设计.md)

## AF-wide 具体改了什么

CIDNet 从低光 HVI 预测三通道增强残差。AF-wide 在残差加回输入、再转换成 RGB 之前做两次校正。

1. **粗校正**把原始低光 HVI 与主干预测残差拼成 6 通道，用平均池化缩至半分辨率，经两个稠密块得到修正量，再双线性上采样并加到主干残差。
2. **细校正**在全分辨率把原始低光 HVI 与粗校正后的残差再次拼接，经一个稠密块输出第二次修正。最终将校正后的残差加回输入 HVI，再用 PHVIT 输出 RGB。两级最后的投影层均从零初始化。

| 模型 | 半分辨率头的宽度 / 每层增长通道 | 全分辨率头的宽度 / 每层增长通道 | 总参数 |
|---|---:|---:|---:|
| CIDNet | — | — | 1,975,569 |
| AF | 32 / 16 | 16 / 8 | 2,111,079 |
| AF-wide | 48 / 24 | 16 / 8 | 2,261,095 |

AF-wide 较 CIDNet 增加 285,526 个参数（14.45%）。半分辨率和全分辨率描述两个头的工作尺寸；它们分别改善哪类误差，由下述观测检验。[AF 实现](af.py) · [加宽配置](af_wide.py) · [训练及 residual-only 对照](README-ae-ai.md) · [FiDeSR 原始残差校正工作](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_FiDeSR_High-Fidelity_and_Detail-Preserving_One-Step_Diffusion_Super-Resolution_CVPR_2026_paper.html)

## 准备与运行

在仓库根目录运行。使用项目训练环境，启用 LPIPS 时需要 `lpips` 包及 AlexNet 权重。项目云环境可先运行：

```bash
source /workspace/.hvi-venv/bin/activate
export TORCH_HOME=/workspace/.cache/hvi-torch
```

`--val-dir` 指向配对划分的父目录，其中包含 `Low/` 与 `Normal/`，或 `low/` 与 `high/`。两张配对图尺寸相同、文件编号对应。`--checkpoint` 接受公共训练器保存的 AF 或 AF-wide 的 `best.pt`、`latest.pt`，从中恢复模型类型和训练时的 `residual_only` 设置。`--baseline` 可选，接受同数据集上独立训练的 baseline 训练器 checkpoint 或 CIDNet 纯 state_dict。

**LOLv2-Real** 使用 gated2、α=0.8，关闭 GT-Mean。请按本机目录调整以下路径，每次为 CSV 选择新文件名。

```bash
python -m experiments.observe_af \
  --checkpoint results/real/af_wide/best.pt \
  --baseline results/real/baseline/best.pt \
  --val-dir ./datasets/LOLv2/Real_captured/Val \
  --protocol lolv2-real --lpips --csv results/observations/real_af_wide.csv
```

**LOLv2-Syn** 使用 plain。同一数据集比较 AF 和 AF-wide 时，只替换校正模型的权重和 CSV 文件名，统一验证图像、baseline、训练预算与选模规则。

```bash
python -m experiments.observe_af \
  --checkpoint results/syn/af/best.pt \
  --baseline results/syn/baseline/best.pt \
  --val-dir ./datasets/LOLv2/Synthetic/Val \
  --protocol plain --lpips --csv results/observations/syn_af.csv
```

CUDA 可用时默认使用 GPU，CPU 可加 `--device cpu`。省略 `--lpips` 可只分析重建误差、PSNR 和 SSIM。脚本打印各阶段的逐图平均值，并将每张图的各阶段指标分别写入 CSV。

## 解读 CSV

用 `image` 和 `stage` 配对行。提供 baseline 权重时，每张图对应四行；仅提供 AF/AF-wide 权重时，每张图对应后三个阶段。

| stage | 读取位置 | 比较问题 |
|---|---|---|
| baseline（B） | 独立 CIDNet 的最终 RGB | 原模型留下了哪些误差？ |
| proposal（P） | AF-wide 主干预测经 HVI 逆变换得到的 RGB | B→P 描述两个分别训练的主干之间的差异 |
| coarse（C） | 同一 AF-wide 加入粗头修正后的 RGB | P→C 衡量粗校正在该 checkpoint 中的实际贡献 |
| final（F） | AF-wide 正常前向的最终 RGB | C→F 衡量细校正在该 checkpoint 中的实际贡献 |

`psnr` 和 `ssim` 越高越好，`mse` 和可选的 `lpips` 越低越好。预测和 GT 按项目评测的 8 位 RGB 口径量化，误差能量按 [0,1] 单位计算。以主分析尺度 8×8 为例：

| 字段 | 读法 |
|---|---|
| global_bias | 每个 RGB 通道的整图平均误差平方后取平均 |
| region8 | 各块的平均 RGB 误差偏离整图平均误差的能量 |
| high8 | 块内像素误差偏离所属块均值的能量 |
| low8 | 块平均误差能量，等于 global_bias + region8 |
| permuted_region8 | 在图内均匀随机置换 RGB 误差向量时，区域项的理论期望 |

对每张图，`mse ≈ global_bias + region8 + high8`（浮点精度）。2×2 和 16×16 字段同理，边界块按实际像素数加权。先看 B 的 `region8 − permuted_region8`；正值说明误差比打散空间位置时更集中。再比较 P→C 和 C→F 各项误差的**逐图下降量**。同时察看各项初始大小，区分消除的绝对能量与相对降幅。

下面用标准库读取 Real 示例的 CSV。正值表示改善，输出包括平均配对差以及改善图数。

```bash
python - results/observations/real_af_wide.csv <<'PY'
import csv
import sys
from collections import defaultdict
from statistics import mean

stages = defaultdict(dict)
with open(sys.argv[1], newline='') as stream:
    for row in csv.DictReader(stream):
        stages[row['stage']][row['image']] = row

for before, after in [('baseline', 'proposal'), ('proposal', 'coarse'), ('coarse', 'final')]:
    if before not in stages:
        continue
    images = stages[before].keys()
    assert images == stages[after].keys()
    for key in ('psnr', 'ssim', 'lpips', 'global_bias', 'region8', 'high8'):
        if key not in next(iter(stages[before].values())):
            continue
        sign = 1 if key in ('psnr', 'ssim') else -1
        gains = [sign * (float(stages[after][i][key]) - float(stages[before][i][key])) for i in images]
        print(f'{before} -> {after}  {key:12s}  {mean(gains):+.6g}  improved {sum(g > 0 for g in gains)}/{len(gains)}')
PY
```

若 P→C 的改善集中在区域项，而 C→F 进一步降低块内误差，结果支持两级分工。若改善集中在 B→P，应进一步检验联合训练对主干的影响。冻结主干、从训练阶段使用 `--residual-only` 的输入对照，以及同容量单尺度对照，属于另外的训练实验；具体判读见[观测设计](AF-wide观测设计.md)。
