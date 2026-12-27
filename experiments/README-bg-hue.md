# BG Hue · 色度引导的亮度与颜色恢复

沿用 [BG Unified 的 i2_additive](bg_unified.py) 作为基线。新实验都能直接从零训练，不依赖 Response 检查点、经验库或额外图像。主干保留普通 LCA 和原有 I_LCA5 旁路。所有组都使用同一个加权二阶亮度坐标 I₂，不学习 β，不启用 Response 加权或局部亮度重分配。

| 启动组名 | I 分支 | 粗校正 | 细校正 | 参数量 |
|---|---|---|---|---:|
| `hue_joint` | I₂ 特征加色度补偿 | 保色提亮参照与初稿比较，校正 I、HV | 分别预测色相转角和饱和度增量 | 2,266,444 |
| `i2_no_obs` | 原 I₂ | 仅看主干初稿 | 仅看粗结果，预测 HV 残差 | 2,261,975 |
| `i2_additive` | 原 I₂ | 原始 HVI 与主干残差 | 原始 HVI 与累计残差 | 2,261,975 |

**测原始观测的作用，比较 `i2_additive` 和 `i2_no_obs`。** 两者参数、初始化、损失与优化设置均可匹配。完整版同时更改亮度入口和两级校正，和基线比较只能衡量整套方案的效果。

## 直接运行

从本仓库根目录执行。将 DATA 换成包含 Train、Val、Test 的数据集目录。各划分下按 `Low/Normal` 或 `low/high` 放置配对图片。可以用 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 分别指定路径。LOLv1 可用 eval15 作最终测试。若只有 Train 和 Test，建议从 Train 留出验证集，并将这批图片从训练中移除。

```bash
RUN=experiments/run_bg_hue.sh
DATA=/data/LOLv2/Real_captured
OUT=./results/hue
export BG_SEED=1140625143

# 两个新版本依次训练。若要重跑同种子原基线，将 both 改成 all
bash "$RUN" train real "$DATA" "$OUT" both --eval-every 1 --lpips
```

若是两张卡分开跑，可在两个终端分别执行以下命令。与上面的顺序训练任选一种，避免同时写入相同目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash "$RUN" train real "$DATA" "$OUT" hue_joint --eval-every 1 --lpips
CUDA_VISIBLE_DEVICES=1 bash "$RUN" train real "$DATA" "$OUT" i2_no_obs --eval-every 1 --lpips
```

另外运行原基线、第二个种子或其他数据集可用以下命令。已有完全一致的基线记录时可跳过基线。

```bash
bash "$RUN" train real "$DATA" "$OUT" i2_additive --eval-every 1 --lpips
BG_SEED=2009891128 bash "$RUN" train real "$DATA" "$OUT" all --eval-every 1 --lpips
bash "$RUN" train v1 /data/LOLv1 "$OUT" both --lpips
bash "$RUN" train syn /data/LOLv2/Synthetic "$OUT" both --lpips
```

| 数据集 | 默认轮数 | 裁剪 / 批量 | 验证和测试 |
|---|---:|---|---|
| real | 1500 | 整图 / 1 | lolv2-real，输出乘 0.8，关闭 GT-mean |
| v1 | 1500 | 256 / 8 | lolv1，开启 GT-mean |
| syn | 500 | 整图 / 1 | plain，关闭 GT-mean |

启动器默认每 10 轮评测。示例中 Real 显式指定每轮评测。三组均使用原配置的 Adam、初始学习率 0.0001、RGB 与 HVI 重建损失。Real 默认关闭 L1、SSIM 和边缘损失，保留权重 0.01 的 VGG 感知损失。VGG19 和可选 LPIPS 的 AlexNet 首次运行可能需要下载。可以通过 `BG_PYTHON` 指定 Python 可执行文件。

## 续训和测试

```bash
bash "$RUN" resume real "$DATA" "$OUT" hue_joint --eval-every 1 --lpips
bash "$RUN" eval real "$DATA" "$OUT" both --lpips
```

每组写入 `OUT/<数据集>/seed_<种子>/bg_hue/<组名>/`。训练留下 `config.json`、`metrics.jsonl`、`latest.pt` 和验证 PSNR 最高轮的 `best.pt`。中断后按组从 latest.pt 续训，沿用原始参数，未启动的组使用 train。eval 读取 best.pt。相同网络结构的两个对照组仍会核对组名，防止混用。历史 bg_unified 检查点仍用原脚本评测。

直接用 Python 评测新实验中的单个检查点时，可以省略组名。评测协议按数据集指定。

```bash
python -m experiments.bg_hue eval --val-dir "$DATA/Test" \
  --checkpoint "$OUT/real/seed_$BG_SEED/bg_hue/hue_joint/best.pt" \
  --eval-protocol lolv2-real --lpips
```

## 完整版做了什么

实现见 [bg_hue_joint.py](bg_hue_joint.py)。低光 RGB 是唯一的图像输入。I₂ 是 0.299、0.587、0.114 加权的 RGB 均方根。颜色先验作用于 I 分支特征，HVI 的正逆变换仍在同一坐标中完成。

1. **亮度入口**。共享 [Hue 编码器](bg_light_cues.py) 把色相相关的归一化 RGB 和饱和度映射到 8 通道。用重叠 3×3 邻域的色相一致性、当前饱和度和 I₂ 算出软权重，在近黑、近灰或颜色分歧强的位置减弱方向提示。将权重、颜色特征和原 I 特征送入零初始化输出层的残差网络。训练时共享读出头预测受 RGB 最小值与最大值约束的明暗图，用相邻区域与 GT 的 CIE L* 相对反差监督。默认 `--hue-weight 0.01`，可设为 0。日志中的 `hue_loss` 是未加权均值，两个对照组不启用它。
2. **粗校正**。从原始 HV 中去掉亮度决定的半径因子，保留色相和饱和度。将它们放到主干初稿的亮度上，得到保色提亮参照。若某一颜色在该亮度下会越过 RGB 上限，两幅内部预览同时降至共同可表示的 I₂，避免单侧截断。两幅预览共用同一个 Hue 编码器和读出头，比较明暗和局部反差。取预览时停止梯度且不使用评测增益，特征和读出头仍能学习。粗头保留原 I₂、低光读出和完整初稿，使用颜色特征和对比结果辅助亮度修正，随后按原方式上采样。
3. **细校正**。输入粗结果、当前饱和度、颜色特征以及原图和粗结果色相夹角的正弦与余弦。网络可向原色靠近，也可以偏离。两个输出分别经 tanh 形成最大半圈的色相转角和有界饱和度增量。按粗亮度对应的半径重建 HV，保持 I₂ 不变。若粗结果无色相则借用原图方向，两者均无色相时保留中性。固定 I₂ 不能保证最终 RGB 的加权灰度 Y 完全不变。

## 去观测对照如何隔离变量

[NoObservationCIDNet](bg_hue.py) 直接复用原版加性校正函数。设 X 是低光 HVI，R 是主干残差，D = X + R 为初稿，C 为各组自己的粗结果。以下均为通道拼接。

| 输入位置 | i2_additive | i2_no_obs |
|---|---|---|
| 粗头与粗亮度引导头，池化前 | [X, R] | [0, D] |
| 细头 | [X, C − X] | [0, C] |

保留六通道张量，前三通道填零。第一层对应的卷积权重因输入为零而没有数据梯度。主干继续接收低光图，初稿和粗结果的梯度路径均保留。该对照测量直接提供原图副本的贡献，无法说明网络中所有原图信息的贡献。只清零 X 同时保留 R 会让校正头失去完整初稿，回答另一个问题。

## 核验

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test*bg_hue.py' -v
```

测试包括固定 D 改变 X、三个校正入口的实际输入、对照组初始化、同亮度预览、超出色域的颜色、角度与饱和度独立变化、训练梯度和启动参数。用同一训练集划分、种子、验证频率和预算进行完整训练后再比较指标。
