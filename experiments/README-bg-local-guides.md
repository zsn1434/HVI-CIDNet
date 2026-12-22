# BG Local 的两组跨分支实验

这两组实验从相同的 [BG Local joint](README-bg-local.md) 出发，独立训练。它们保留原来的逐图几何亮度坐标、色相连续性、极暗色度收缩、粗校正和 I_LCA6 控制的局部亮度分配。两组都不启用 Gamma 饱和度映射、九参数坐标或互补观测。

| 启动名 | Python 模块 | 改动位置 | 总参数量 |
|---|---|---|---:|
| baseline | experiments.bg_local | 原版 joint | 2,287,146 |
| structure | [experiments.bg_local_structure](bg_local_structure.py) | 局部亮度方向、色度投影、HV_LCA2 查询与 I_LCA2 键值 | 2,288,509 |
| response | [experiments.bg_local_response](bg_local_response.py) | I_LCA2 和 HV_LCA2 的加权通道注意力 | 2,287,146 |

参数量为模型全部参数的元素个数。两种新方案都会增加一些计算。短训练验证了执行流程，恢复质量需要在相同数据划分和预算下测量。

## 1　训练、续训和评测

在仓库根目录运行。使用原项目的 PyTorch 环境，VGG19 感知损失与 AlexNet LPIPS 首次运行需要预训练权重。每个数据划分内放置 Low/Normal 或 low/high 配对目录。若 Real 只有 Train 和 Test，从 Train 固定留出一份独立验证集，各实验复用相同划分。脚本没有自动把 Test 用作 Val。

### LOLv2-Real

~~~bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_local_guides.sh
export BG_SEED=1140625143

bash "$RUN" train real "$DATA" "$OUT" structure
bash "$RUN" train real "$DATA" "$OUT" response
bash "$RUN" train real "$DATA" "$OUT" baseline
~~~

每条命令都是一项完整实验。第二颗种子可将 BG_SEED 改为 2009891128。默认从头训练。若希望从已有 BG Local joint 检查点初始化，在任一新方案的训练命令末尾添加下面的选项，使用新的输出目录。

~~~bash
BG_RUN=structure_warm bash "$RUN" train real "$DATA" "$OUT" structure \
  --init-bg-local /path/to/bg_local/best.pt
BG_RUN=response_warm bash "$RUN" train real "$DATA" "$OUT" response \
  --init-bg-local /path/to/bg_local/best.pt
~~~

初始化只迁移原架构的模型权重，实验参数由本次命令确定。结构版的两个特征投影头以零权重启动，初始输出与同权重基线一致。响应版立即使用分组注意力。两组都支持用 --init 加载原始 CIDNet 的裸 state_dict。

~~~bash
# 续训时沿用同一个目录、种子、总轮数、模型与损失配置，去掉 --init-bg-local
bash "$RUN" resume real "$DATA" "$OUT" structure

# inspect 默认读取 Val 和 best.pt，写入新的 inspection.json
bash "$RUN" inspect real "$DATA" "$OUT" structure
bash "$RUN" inspect real "$DATA" "$OUT" response

# 确定模型后在 Test 评测
bash "$RUN" eval real "$DATA" "$OUT" structure --lpips
bash "$RUN" eval real "$DATA" "$OUT" response --lpips
~~~

结果路径为 OUT/数据集名/运行名/seed_种子，含 config.json、metrics.jsonl、latest.pt 和按验证 PSNR 选择的 best.pt。BG_RUN 默认等于启动名。自定义运行名时在续训、诊断和评测中也要指定。重复诊断可用 --out 换一个文件名。BG_CHECKPOINT 可指定检查点路径。评测从检查点恢复模型开关，数据协议由脚本指定。

### LOLv1 与 LOLv2-Synthetic

~~~bash
RUN=experiments/run_bg_local_guides.sh
OUT=./results/bg_guides
V1=./datasets/LOLv1
SYN=./datasets/LOLv2/Synthetic
# 如目录名不同，可用 BG_TRAIN、BG_VAL 和 BG_TEST 分别指定
for variant in structure response; do
  bash "$RUN" train v1 "$V1" "$OUT" "$variant"
  bash "$RUN" train syn "$SYN" "$OUT" "$variant"
done
~~~

| 配置 | 默认训练轮数 | 裁剪和 batch | 评测协议 |
|---|---:|---|---|
| real | 1500 | 全图，1 | lolv2-real，内部增益 0.8，不做 GT-mean |
| v1 | 1500 | 256×256，8 | lolv1，启用 GT-mean，最终评测优先使用 eval15 |
| syn | 500 | 全图，1 | plain，不做 GT-mean |

学习率为 0.0001，默认每 10 轮验证一次。real 在 RGB 和 HVI 域都只开 VGG 感知损失，v1 和 syn 沿用 runner 默认的重建及感知权重。两版保留原 BG Local 的辅助损失。结构版另有一个默认权重 0.05 的结构损失。GT-mean 使用了参考图亮度，报告时请单列协议。LPIPS 使用原分辨率、AlexNet，图像按 0 到 255 的像素值转换到 [-1,1]。

### 直接调用 Python

~~~bash
python -m experiments.bg_local_structure train --help
python -m experiments.bg_local_response train --help
python -m experiments.bg_local_analysis --help
~~~

直接使用 Python 入口时，按数据集显式传入轮数、裁剪、批次、损失权重和评测协议。具体组合见[运行脚本](run_bg_local_guides.sh)。例如以下为 Real 的完整训练命令，替换模块名和输出目录即可跑另一组。

~~~bash
python -m experiments.bg_local_structure train \
  --train-dir "$DATA/Train" --val-dir "$DATA/Val" --out "$OUT/manual_structure" \
  --seed 1140625143 --epochs 1500 --eval-every 10 --crop 0 --batch-size 1 \
  --lr 0.0001 --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 \
  --perceptual-weight 0.01 --eval-protocol lolv2-real \
  --intensity-order 2 --beta-mode image --local-mode joint
~~~

## 2　结构引导版

[局部方向和投影实现](structure_axis.py) · [网络和训练入口](bg_local_structure.py)

### 共享亮度表征

设 M 为 RGB 最大值，I_r 为加权幂平均亮度。两版使用同一整图缩略图预测 β，默认 r=2。

$$
I_r=(0.299R^r+0.587G^r+0.114B^r)^{1/r},\qquad
s=\log(I_r/M),\qquad \log I_\beta=\log M+\beta s .
$$

纯黑像素取 s=0，对数下限 1e-6。正向 HVI 变换、色度半径和 RGB 逆变换使用同一个整图 β。结构版的局部系数只决定内部投影方向，避免给相邻像素使用彼此不一致的解码标尺。

### 如何选取局部方向

先对原分辨率的 log M、s 和二维色度 z 做 4×4 均值池化。在四分之一分辨率取步长为 1 的 2×2 窗口，每个窗口覆盖原图 8×8。相邻窗口重叠一半。设 D 为四点去均值，局部候选为

$$
L_b=D\log M+bDs,\qquad b\in\{0,0.25,0.5,0.75,1\}.
$$

在共享曝光倍率且没有裁剪时，局部去均值消除公共的对数增益。真实噪声、黑位截断和饱和会破坏这种一致性。

从两个端点方向做 Gram-Schmidt 得到正交基 Q，优先使用能量较大的方向。一个低光输入卷积头从上述四通道预测三个数，经 tanh 得到 a、b、c，构成下三角因子 A。用半正定矩阵 K 对候选方向打分。

$$
A=\begin{pmatrix}1+a&0\\b&1+c\end{pmatrix},\qquad
K=AA^\top/\operatorname{tr}(AA^\top),\qquad
R_j=\frac{L_{j/4}^\top Q K Q^\top L_{j/4}}{L_{j/4}^\top L_{j/4}},\quad j=0,\ldots,4.
$$

K 是学习得到的结构评分矩阵。模型没有直接监督 K 等于真实条件协方差。五个候选采用以整图 β 为均值的二项先验，按评分软选择。

$$
p_j\propto {4\choose j}\beta^j(1-\beta)^{4-j}\exp(R_j/\tau),\qquad
\beta_B=\sum_{j=0}^4p_j j/4 .
$$

式中 p 归一化后求期望，温度默认 0.2，下限为 0.02。评分头末层零初始化，此时非退化候选得分相同。共线或平坦窗口直接使用整图 β。固定 β 对照同时固定全图与局部坐标。若全图 β 已饱和到 0 或 1，二项先验只保留该端点，局部选择也会退化为全图选择。

训练期间，令 T 为配对正常曝光图上相同窗口内的去均值对数亮度。默认采用 MaxRGB，也可选择固定加权灰度。仅用 T 计算下式，GT 不输入评分头、注意力或推理路径。

$$
\mathcal L_{\rm structure}=\operatorname{mean}_{B}\left(1-
\frac{\langle L_{\beta_B},T\rangle^2}{\|L_{\beta_B}\|^2\|T\|^2}\right).
$$

此项比较空间方向，允许亮暗反向，亮暗极性仍由原重建目标约束。两幅图中窗口所有像素的最大通道都需落在 [4,250] 的八位范围，且参考方向非退化。无有效窗口时返回零。近零方向按零向量处理。固定 β 时跳过该辅助项。

### 如何修改两路 LCA

先去除亮度半径，得到 z=S(cos θ,sin θ)。把四个位置的色度分别去均值得到 Z，按同一空间方向投影。

$$
u=L_{\beta_B}/\|L_{\beta_B}\|,\qquad
Z_\parallel=uu^\top Z,\qquad Z_\perp=Z-Z_\parallel .
$$

对每个窗口计算后，用每个位置实际参与的窗口数归一化，将两组分量折回四分之一分辨率，再乘回池化后的 HVI 半径。零亮度方向把全部变化保留在剩余分量中。沿空间维度计算投影，通道维度仍交给原 CAB。

两个独立的 1×1 卷积将四通道信息映射为特征残差。HV_LCA2 用它更新色度侧的查询输入，I_LCA2 用它更新色度侧的键和值输入。两路保留原来的前馈和残差连接。原始瓶颈输入、深层交互和解码连接不变。

## 3　坐标响应版

[响应统计和加权注意力实现](response_attention.py) · [网络入口](bg_local_response.py)

在四分之一分辨率，用重叠的 3×3 邻域估计局部标准差 c、d 和协方差 t。边界窗口只计有效位置。

$$
c=\operatorname{Std}(\log I_\beta),\qquad
d=\operatorname{Std}(s),\qquad
t=\operatorname{Cov}(\log I_\beta,s).
$$

局部方差对 β 的导数为 2t。默认 joint 将反差、敏感度和两者的同向程度合成一个分组权重。

$$
w=\frac{cd+t}{2(c+0.05)(d+0.05)}.
$$

w 是用于分组的统计量，不代表噪声为真的概率。两组共享原有 Q、K、V、温度和输出投影。以 w 与 1−w 分别计算通道相关矩阵，归一化沿空间维度进行。

$$
A(w)=\operatorname{softmax}\left(\tau\,\operatorname{norm}(Q\sqrt w)\operatorname{norm}(K\sqrt w)^\top\right).
$$

每个位置 i 接收的消息为

$$
O_i=(1-w_i)A(1-w)V_i+w_iA(w)V_i.
$$

采用加权内积避免零权重处开方的梯度问题。空组退回全图统计。空间权重恒定时，在正常数值范围内恢复原 CAB。该版本无新增可训练参数，默认同时改变 I_LCA2 和 HV_LCA2。

## 4　建议的消融顺序

先用相同初始化、数据、优化器、种子和轮数运行 baseline、structure、response。再使用不同的 BG_RUN 避免覆盖已有结果。

~~~bash
DATA=./datasets/LOLv2/Real_captured
OUT=./results/bg_guides
RUN=experiments/run_bg_local_guides.sh

# 固定二阶均方根，同时固定全图和局部坐标
BG_RUN=structure_rms bash "$RUN" train real "$DATA" "$OUT" structure --beta-mode fixed --fixed-beta 1
# 保留整图 β 与结构监督，移除局部选轴
BG_RUN=structure_global bash "$RUN" train real "$DATA" "$OUT" structure --structure-axis global
# 同样的投影适配器，打乱空间对应
BG_RUN=structure_shuffle bash "$RUN" train real "$DATA" "$OUT" structure --projection-mode shuffle
# 单独检验跨曝光辅助监督
BG_RUN=structure_noloss bash "$RUN" train real "$DATA" "$OUT" structure --structure-weight 0
# 使用前期仅含强度乘积的方案
BG_RUN=response_product bash "$RUN" train real "$DATA" "$OUT" response --response-mode product
# 对照组使用纯反差或错位的引导图
BG_RUN=response_contrast bash "$RUN" train real "$DATA" "$OUT" response --response-mode contrast
BG_RUN=response_shuffle bash "$RUN" train real "$DATA" "$OUT" response --response-mode shuffle
~~~

| 选项 | 含义 |
|---|---|
| --structure-target max / luma | 参考方向使用 MaxRGB 或固定加权灰度 |
| --structure-axis local / global | 局部软选择或只用整图 β |
| --structure-temperature | 选择温度，默认 0.2 |
| --structure-weight | 额外结构损失权重，默认 0.05 |
| --projection-mode split / tied / shuffle / off | 独立分量、两分量等权合并、图内错位、关闭查询和键值增量 |
| --structure-branch both / i / hv | 改动两路、只改 I 接收侧、只改 HV 接收侧 |
| --response-mode joint / product / contrast / shuffle / off | 带符号协方差、反差与敏感度乘积、纯反差、图内错位、原 CAB |
| --response-branch both / i / hv | 选择接收侧 |
| --local-mode off | 关闭末级亮度分配，保留粗校正和新增的编码端机制 |

product 使用 φ(c)φ(d)，contrast 使用 φ(c)²，其中 φ(x)=x/(x+0.05)。两版的 shuffle 都是确定性的图内循环平移。若要还原原版 joint 的计算和损失，结构版需同时给 --projection-mode off --structure-weight 0，响应版使用 --response-mode off。正式基线可直接运行 baseline。

### 观察是否真的学到差异

inspect 会输出逐图值和图像等权均值。原有 off、a、b、model 对照仅切换 I_LCA6 控制的末级亮度分配，诊断 RGB MAE 使用浮点值且不做 GT-mean。新增 LCA2 的对照请按上面的开关独立训练。

- 结构版关注 beta、local_beta、local_beta_std 与 local_delta_abs。若局部 β 长期接近整图 β，比较 global 和固定二阶均方根。parallel_rms 与 residual_rms 记录重叠平均和暗部收缩后的分量幅度。
- 响应版关注 contrast、sensitivity、covariance、response_weight 与 response_std。若权重几乎不随位置变化，分组注意力可能接近原始计算。off 模式不计算引导图。
- 诊断统计包含网络输入的反射补边。比较原图误差时按原尺寸截取。不要在 Test 上挑选训练轮次或分组超参数。

## 5　回归测试

~~~bash
python -m unittest discover -s tests -p 'test_bg_local*.py' -v
python -m unittest discover -s tests -p 'test_response_attention.py' -v
~~~
