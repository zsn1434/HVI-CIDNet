# BG Local 的 E3–E6 实验

这轮只改编码端四分之一分辨率的 `I_LCA2` 和 `HV_LCA2`。先回答两个问题。局部亮度方向能否同时指导颜色分解与通道交互？固定整图 β 后，这种交互还有多少收益？

## 直接运行

沿用原 BG Local 的 Python 环境，在仓库根目录执行。下面以只有 Train 和 Test 的 LOLv2-Real 为例。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_geometry
python -m experiments.run_bg_geometry train real "$DATA" "$OUT" --holdout 30 -- --lpips
```

按 E3、E4、E5、E6 串行训练，默认种子为 1140625143。若已有独立 Val，删掉 `--holdout 30`。若此前训练用过其他划分，请复用对应的 Train 和 Val，或在本轮相同划分上重跑 E0–E2。请勿将用 Test 选出的历史峰值当作验证集基线。

- 自定义组别、种子、留出数和 `--dry-run` 写在单独的 `--` 前。训练参数和 `--lpips` 写在其后。中断后重跑原命令，启动器对已保存 `latest.pt` 的组自动续训。换方案参数、划分或总轮数请使用新目录。
- 若要先验证环境，另选输出目录，把 `--lpips` 换成 `--epochs 1 --device cpu --workers 0 --perceptual-weight 0 --l1-weight 1`。正式训练需要 VGG19 权重，启用 LPIPS 另需 AlexNet 权重。
- 可在 `--` 后加 `--init-bg-local /path/to/joint/best.pt` 让 E1–E6 复用原版 joint 权重。E0 不支持此选项。跨组比较请统一初始化方式，避免使用见过留出集或按 Test 选出的检查点。

同一划分上比较七组、两颗种子的完整命令如下。它将启动 14 项训练。

```bash
python -m experiments.run_bg_geometry train real "$DATA" "$OUT" --holdout 30 \
  --schemes e0 e1 e2 e3 e4 e5 e6 --seeds 1140625143 2009891128 -- --lpips
```

| 组别 | LCA2 如何使用颜色 | 注意力分组依据 | 整图 β |
| --- | --- | --- | --- |
| E0 / BG Local | 原始交互 | 原始通道注意力 | 学习 |
| E1 / Structure | 两种色度分量共同输入投影 | 原始通道注意力 | 学习 |
| E2 / Response | 原始特征 | 亮度反差、响应强度和协方差 | 学习 |
| E3 / 直接组合 | 两种色度分量共同输入投影 | E2 的统计权重 | 学习 |
| E4 / 几何权重 | 原始特征，两个色度投影头冻结且跳过 | 局部亮度方向变化 | 学习 |
| E5 / 统一方案 | 两条路径分别接收平行和正交色度分量 | 与色度分解共用局部方向 | 学习 |
| E6 / 固定整图 β | 同 E5 | 同 E5，局部选择仍可训练 | 固定为 0.5 |

优先比较 E5 和 E4，检验分开提供两类色度的作用。E5 和 E6 检验可学习的整图 β 相对固定值的贡献。E5 和 E3 比较整套统一方案与直接组合，二者同时改变了分组依据和色度输入，不能单独归因。E4 相对 E2 还加入了选向网络及结构监督，同样需要区分。

## 数据与评测协议

每个划分使用 `Low/Normal` 或 `low/high` 目录。可设置 `BG_TRAIN`、`BG_VAL`、`BG_TEST`。LOLv1 也支持 `our485` 和 `eval15`。留出功能沿用[逐像素 β 实验](README-bg-beta.md)的分组逻辑，在训练集内按解码后相同的参考图分组，用符号链接生成固定划分。只在最终评测时读取 Test。

| 选项 | 默认训练 | 评测 |
| --- | --- | --- |
| real | 全图 batch 1，1500 轮，感知损失和辅助项 | LOLv2-Real，内部增益 0.8 |
| v1 | 裁剪 256，batch 8，1500 轮 | LOLv1，含 GT-mean |
| syn | 全图 batch 1，500 轮 | plain |

三个预设均使用学习率 0.0001，每 10 轮及最后一轮验证。v1 的 GT-mean 会抵消一部分全局亮度误差，需单独标明。建议在同一验证集、种子和评测频率下比较，再核对独立测试集。

```bash
# 按验证 PSNR 最佳轮次汇总同轮指标
python -m experiments.run_bg_geometry summary real "$DATA" "$OUT"
# 加载各组 best.pt，在 Test 上独立评测
python -m experiments.run_bg_geometry eval real "$DATA" "$OUT" -- --lpips
```

默认汇总 E3–E6，写入 `$OUT/real/summary.csv` 和 `$OUT/real/test.csv`。若训练时另选 `--schemes` 或 `--seeds`，汇总与评测也要加上相同选项。每次 CSV 仅记录所选组别。各组目录为 `$OUT/real/e5/seed_1140625143/` 等，完整逐轮日志见 `metrics.jsonl`。

## 方向如何控制 LCA2

整图缩略图预测一个 β，统一用于 HVI 编码、色度半径和 RGB 解码。局部选择器沿用 [Structure](README-bg-local-guides.md) 的五个候选值和以整图 β 为中心的先验。它在四分之一分辨率的重叠 2×2 窗口上工作，覆盖原图 8×8、步长 4。局部系数仅指导特征交互。

将窗口内去均值的对数亮度记作 $L$，去均值的坐标响应记作 $C$。整图 β 变为局部 β 时，方向变为 $L'=L+\Delta\beta C$。与原方向平行的响应改变已有反差，垂直部分可以改变相对明暗分布。E4–E6 用两方向夹角的正弦平方计算权重。

$$
w=1-\frac{\langle L,L'\rangle^2}{\|L\|^2\|L'\|^2}
$$

- 实现中使用正交残差能量比，避免接近零时相减损失精度。近乎平坦或两方向内积为负时该窗口取 0。重叠位置取平均。权重只反映方向变化，不保证恢复质量。
- E5/E6 以 $L'$ 分解色度。低权重路径使用平行分量，高权重路径使用正交分量。两路保留原特征并共享 CAB 投影。HV 从 I 查询时改变色度侧 Q，I 从 HV 查询时改变色度侧 K 和 V。每个位置按权重混合两套通道注意力的输出。
- 保留原瓶颈输入、I_LCA6 系数头、粗校正和 2×2 块内亮度重分配。E3–E6 沿用 E1 的结构监督，默认 `--structure-weight 0.05 --structure-target max`。配对参考图只用于训练监督和评测。
- E6 固定全局 β，保留局部选向和结构损失。`--fixed-beta 0.5` 仅作用于 E6。若选 0 或 1，原二项先验会锁定端点。若打算固定全局和局部，可单独运行 `--schemes e6 -- --structure-axis global`，此时角度权重为零。

## 判断第二条路径有没有生效

选向头零初始化时局部方向接近整图方向。正弦平方在零角处的一阶导数为零。尤其是 E4，训练初期主要靠结构监督启动局部选择。先检查以下日志，再解释最终 PSNR。

| 训练日志 | 含义 |
| --- | --- |
| `beta_mean`、`local_shift` | 整图 β 平均值、局部与整图 β 之差的平均绝对值 |
| `gate_mean`、`gate_peak` | 权重均值、每张训练图最大权重的平均值 |
| `active_fraction` | 权重大于 0.01 的格点占比。0.01 只用于记录，不参与网络计算 |
| `valid_windows`、`loss_structure` | 参与结构监督的窗口比例和未乘权重的损失。关闭该项时均记 0 |
| `draft_out_fraction`、`floor_fraction` | 原始亮度初稿超出 [0,1] 的比例、粗校正后低于正值下限的比例。仅记录，不据此中断训练 |

E3 的权重来自原 Response，不能直接与 E4–E6 的角度大小比较。如果 E5 的 `local_shift` 或 `active_fraction` 长期接近零，使用以下对照。已有 Val 时替换验证集路径，输出 JSON 需使用新文件名。

```bash
python -m experiments.bg_local_analysis --checkpoint "$OUT/real/e5/seed_1140625143/best.pt" \
  --val-dir "$OUT/real/split/Val" --eval-protocol lolv2-real --check-gate \
  --out "$OUT/real/e5-gate.json"
```

此命令固定模型权重和色度分解，分别将 LCA2 权重清零、空间平移半幅。比较 `model_rgb_mae`、`gate_zero_rgb_mae`、`gate_shift_rgb_mae`，越低越好。`gate_zero_output_change` 和 `gate_shift_output_change` 衡量改动前后的 RGB 输出绝对变化。均为 0–255 浮点刻度，不做 GT-mean。清零仍保留第一条路径。输出几乎没变时，不能把指标改善归因于第二条路径。此检查只说明当前检查点对权重的依赖，需结合独立训练对照。

## 下一轮可独立验证的两件事

1. 先固定 LCA2 方案，保留整图 β 预测头作为对照。让整图和局部对同一组候选亮度打分，比较全局汇总和局部修正能否比直接回归 β 更稳定。检查候选集中程度和归一化前后的选向变化。
2. 固定 β 估计方式，再按编码器、瓶颈和解码器逐步扩展。每个尺度从同一亮度定义计算对应窗口方向。当前 `AFBackbone.quarter_decoder` 没有使用 `I_LCA5` 的输出，接回该路径会同时改变网络连线，需另设对照。LCA6 还要保留给局部亮度头的 CAB 消息。
