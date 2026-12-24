# BG Local · 曝光与颜色协同恢复

这组实验研究两个问题。恢复颜色时，固定低光输入确定的亮度方向，能否减少明暗偏移？各尺度的颜色变化能否帮助 LCA 选择跨分支交互方式？

从仓库根目录运行。入口为 [run_bg_direction.py](run_bg_direction.py)，模型为 [bg_local_direction.py](bg_local_direction.py)。组号仅在本启动器内有效，与旧的 Geometry 和 Dynamic 实验分开保存。

## 先比较 E2、E3，再比较 E5、E6

| 组别 | 亮度坐标与解码 | 注意力 | 要检验的问题 |
|---|---|---|---|
| e0 | 原始 CIDNet，MaxRGB | 原始 | 复用原始网络做对照 |
| max | BG Local 固定 β=0 | BG Local | 保留粗校正和局部再分配时，MaxRGB 的结果 |
| e1 | 原 BG Local joint，缩略图预测整图 β | BG Local | 与已有主线对照 |
| e2 | 反调和平均 P，输出侧重新计算权重 | BG Local | 只换输入坐标与配套的 P 逆变换 |
| e3 | 固定低光输入确定的通道权重 | BG Local | 与 e2 的输入相同，改变输出和监督使用的亮度方向 |
| e4 | MaxRGB 与固定输入投影做几何插值，默认 β=0.5 | BG Local | 保留峰值分量是否更稳 |
| e5 | 默认沿用 e3 | 原 Response 双向 LCA2 | 与单层、静态响应对照 |
| e6 | 默认沿用 e3 | 六处颜色读出，11 个生效的 LCA 更新 | 测试多尺度动态曝光响应 |

e2–e6 使用相同的 BG Local 粗校正与 2×2 区域内亮度分配，移除原来的整图 β 预测器。局部分配的颜色方向随亮度端点同步改变。各组保留同一份检查点结构，共 2,273,174 个参数。三个颜色读出头共 765 个参数，仅在 e6 启用引导时参与训练。

### 快速运行

下面以 LOLv2-Real 为例。使用已有的 HVI-CIDNet Python 环境。VGG 感知损失需要 VGG19 权重，启用 `--lpips` 时使用 AlexNet。若已有独立的 Val 目录，去掉 `--holdout 30`。否则示例从 Train 按正常曝光图像素哈希留出 30 组，并让不同方案、不同种子共用划分。

```bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_direction
python -m experiments.run_bg_direction train real "$DATA" "$OUT" \
    --holdout 30 --schemes e2 e3 e4 e5 e6 --seeds 1140625143 2009891128 -- --lpips
```

默认运行 e2–e6。加入前面三个对照时改为 `--schemes e0 max e1 e2 e3 e4 e5 e6`。只想验证输入方向时用 `--schemes e2 e3`。默认种子为 1140625143。单卡按种子、组别依次运行。在分隔符 `--` 前加 `--dry-run` 可打印实际命令。

| 数据集 | 数据目录 | 训练预设 | 评测预设 |
|---|---|---|---|
| real | Train / Val / Test | 全图，batch 1，1500 轮 | 内部增益 0.8 |
| syn | Train / Val / Test | 全图，batch 1，500 轮 | plain |
| v1 | our485 / Val / eval15 或 Train / Val / Test | 256 裁剪，batch 8，1500 轮 | LOLv1，GT-mean |

每个数据划分有 Low/Normal 或 low/high 配对目录，支持 `BG_TRAIN`、`BG_VAL`、`BG_TEST` 覆盖实际路径。学习率默认 0.0001，验证间隔 10 轮。Real 沿用 BG Local 的 RGB/HVI 感知损失及局部校正损失，RGB/HVI 的 L1、SSIM、边缘损失权重为零。正式比较请在相同划分与设置下重跑基线。

```bash
python -m experiments.run_bg_direction train v1 ./datasets/LOLv1 "$OUT" --holdout 30 -- --lpips
python -m experiments.run_bg_direction train syn ./datasets/LOLv2/Synthetic "$OUT" --holdout 30 -- --lpips
```

### 续训与测试

原命令重跑会读取同目录的 latest.pt，复用原有轮数和超参数。换配置时使用新输出目录。训练和评测都用相同的种子列表及组别。以下命令对应第一条 Real 训练示例。

```bash
python -m experiments.run_bg_direction summary real "$DATA" "$OUT" --seeds 1140625143 2009891128
python -m experiments.run_bg_direction eval real "$DATA" "$OUT" --seeds 1140625143 2009891128 -- --lpips
```

运行目录为 `OUT/数据集/组别/seed_种子/`。每次汇总将所选运行写入数据集目录下的 summary.csv，取验证 PSNR 最高轮的同轮指标。eval 读取 best.pt，在 Test 上评测并写 test.csv。两者均按本次选中的组和种子生成。全组汇总时请明确传递所有组别与种子。

默认从头训练。可以在分隔符后加 `--init /path/to/cidnet.pth` 加载原始 CIDNet 裸权重。只运行 e2–e6 时也支持 `--init-bg-local /path/to/bg_local/best.pt`，迁移主干及粗细头，旧 β 网络被移除，颜色读出头重新初始化。两种初始化互斥，续训时只使用本组 latest.pt。

## 计算方法

### E2 与 E3 如何隔离方向的作用

设低光 RGB 为 X，当前待度量的 RGB 为 Z。每个像素沿颜色通道归一化，黑色位置回退到等权。具体实现见 [exposure_axis.py](exposure_axis.py)。

$$
w(X)=X/\sum_c X_c,\qquad P(Z)=\frac{\sum_c Z_c^2}{\sum_c Z_c},\qquad I_X(Z)=w(X)^\top Z.
$$

默认窗口为 1。此时 E2 和 E3 的输入均为 P(X)，色相和按亮度收缩的 HV 半径也一致。E2 在目标和解码时使用 P(Z)，E3 始终保留 w(X)。非黑像素上有

$$
\frac{I_X(Y)}{I_X(X)}=\frac{X^\top Y}{X^\top X}.
$$

右侧是用单个倍数乘 X 以逼近 Y 时的最小二乘解。该恒等式成立不等于 RGB 恢复效果一定提升。它也无法区分物体固有颜色、白平衡误差或光源色偏。显式投影目标只出现在训练损失中，模型前向及权重计算均无须 GT。

E4 的坐标为 $I(Z)=M(Z)^{1-\beta}I_X(Z)^\beta$，其中 M 是最大通道。每个方案均用同一坐标计算输入 I、HV 半径、校正目标和解码分母。设 U 是从 HV 还原的峰值归一化方向，则重建为 $\hat Y=\hat I U/I(U)$。为防止颜色方向接近正交导致除零，解码分母下限取 1/255。限幅、分母保护和数据集指定的评测增益都可能改变严格等亮度关系。

- `--anchor-window 5` 先用重叠的 5×5 滑动均值再归一化，适用于 e3–e6。此时投影方向来自邻域，E2/E3 输入相等与逐点最小二乘恒等式不再保证。建议另开目录做消融。
- `--fixed-beta 0.7` 将 e4、e5、e6 共同切换到 β=0.7 的混合坐标。默认 e4 为 0.5，e5、e6 为 1。β 的取值固定，自适应来自逐像素的三通道权重。
- 学习色相、暗区色度收缩及局部结构校正的原有路径保留。局部再分配沿用 BG Local 的正交投影，将颜色响应换为当前第二端点相对 M 的对数比。关闭原有末级分配可用 `--local-mode off`。

### E5 和 E6 如何区分静态与动态响应

E5 复用原 [Response](README-bg-local-guides.md) 的加权二阶响应、当前输入的对数亮度和 3×3 协方差，只影响四分之一分辨率的两条 LCA2 跳连。它是静态响应对照。

E6 在每次交互前，从当前 HV 特征经 1×1 卷积读出三通道对数比例，减去最大值后取指数得到峰值为 1 的方向 $U_l$。同一分辨率的编码端、解码端复用读出头。原图经面积平均后做峰值归一化得到 $U_0$，输入权重图按同样尺度取均值得到 $w_l$。

$$
D_l=\log\frac{w_l^\top U_l}{w_l^\top U_0},\qquad g_l=1-\exp(-|D_l|).
$$

D 表示颜色更新对共同增益的影响，零输入位置响应置零。以变化幅度为依据，将 g 与 1−g 分别用于通道相关矩阵，再按位置混合消息。正负号保留在 D 中，分组只看幅度。两组复用原 Q/K/V 参数。混合坐标下 D 仍衡量投影端点相对峰值的变化。

两条分支都从交互前的特征取值。第 2 级仅改变跳连，瓶颈读取交互前的特征。第 5 级只更新 HV，I_LCA5 保持旁路。I_LCA6 的实际 CAB 消息仍用于末级颜色校正系数。

为约束读出头的含义，训练时比较预测方向与同尺度参考图方向，使用六级平均 L1，排除纯黑目标，默认权重 0.05。主 RGB 及固定参考 HVI 重建损失仍沿用旧设置。GT 不参与任何门控的计算。e6 相对 e5 同时改变了引导信息、层数和读出监督，单独比较二者无法归因。

## 消融与冻结诊断

使用不同的输出目录，保持默认的 E6 其余设置。以下三组分别测试恒定权重、空间错位以及移除读出监督。

```bash
for MODE in constant shuffle; do
    python -m experiments.run_bg_direction train real "$DATA" "${OUT}_$MODE" \
        --holdout 30 --schemes e6 -- --drift-mode "$MODE" --lpips
done
python -m experiments.run_bg_direction train real "$DATA" "${OUT}_no_aux" \
    --holdout 30 --schemes e6 -- --readout-weight 0 --lpips
```

constant 以每张图的门控均值替代空间分布，保留颜色方向监督。shuffle 在每级沿两个维度各平移半幅。off 同时关掉动态路径和方向监督，默认坐标下与 E3 计算一致。比较多项设置时，注意控制种子与曝光协议。

```bash
python -m experiments.bg_local_analysis \
    --checkpoint "$OUT/real/e6/seed_1140625143/best.pt" --val-dir "$OUT/real/split/Val" \
    --eval-protocol lolv2-real --check-gate --out "$OUT/real/e6_diagnostics.json"
```

若使用独立 Val，换为实际目录。输出 JSON 需使用新文件名。冻结诊断会将注意力切换为 off、constant、shuffle 并比较 RGB 误差。这里的 gate_off 指跨分支引导关闭，旧的 off_rgb_mae 指关闭末级分配。诊断采用浮点 RGB 且不做 GT-mean。

- `gate_std` 与各层的 `lca*_gate_std` 显示空间权重是否趋于常数。统计含网络反射补边，RGB 误差已裁回原尺寸。
- `readout_loss` 是未加权的颜色方向误差。即使将监督权重设为零，也可以查看读出质量。
- `floor_fraction` 记录粗校正后亮度触发正值下限的比例。`axis_floor_fraction` 记录逆变换分母触及保护区的比例。`clip_fraction` 记录重建 RGB 通道超过 1 的比例。
- e2、e3 和默认的 e5、e6 中 `beta_mean=1` 是固定端点设置。未启用动态路径时相关统计记为零。

## 回归测试

```bash
python -m unittest discover -s tests -p 'test_*direction.py' -v
python -m unittest discover -s tests -p 'test_exposure_axis.py' -v
python -m unittest discover -s tests -v
```
