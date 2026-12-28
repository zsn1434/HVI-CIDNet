# BG 三路亮度检索与 Hue 引导解码

三个版本都能从零训练，沿用 `bg_light_prior` 的 `max_additive` 主干和 Hue 编码器。它们不需要 Response 权重、外部经验库、预训练的先验网络或额外数据。

| 组名 | 亮度入口 | 粗校正和细校正 | 解码器 | 参数量 |
| --- | --- | --- | --- | ---: |
| `retrieve` | MaxRGB、Hue、I₂ 软检索 | 沿用原有两个加性校正头及其输入 | 原主干 | 2,264,776 |
| `shared` | 同上 | 粗头读原始和检索亮度，细头读共享 Hue | 原主干 | 2,264,856 |
| `decoder` | 同上 | 与 shared 相同 | 第 4、6 层双分支联动 | 2,271,192 |

建议用同一种子对照 `hue_residual` 和 `retrieve`，再对照 `retrieve → shared → decoder`。前一对同时改变了入口融合方式和候选信息，无法单独归因于检索。后一组的两次对照分别检验校正参照、解码器引导的作用。三组独立训练，顺序运行时不共享权重。当前没有这三组的完整训练分数。

## 快速运行

在 HVI-CIDNet 项目根目录中执行，使用已有 BG Python 环境。将 DATA 改为对应数据集路径。Real 和 Syn 默认使用 Train/Low、Train/Normal、Test/Low、Test/Normal，也支持各划分下的 low/high。v1 优先读取 our485 和 eval15。

```bash
RUN=experiments/run_bg_hue_retrieval.sh
DATA=/path/to/LOLv2/Real_captured
OUT=results/hue_retrieval
export BG_SEED=2009891128
bash "$RUN" train real "$DATA" "$OUT" all --lpips
```

也可将 all 换成单独的组名。以下示例用于单组续训、评测以及在其他数据集独立训练。

```bash
bash "$RUN" resume real "$DATA" "$OUT" decoder --lpips
bash "$RUN" eval real "$DATA" "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train syn /path/to/LOLv2/Synthetic "$OUT" all --lpips
BG_SEED=1140625143 bash "$RUN" train v1 /path/to/LOLv1 "$OUT" all --lpips
```

- `BG_TRAIN`、`BG_VAL`、`BG_TEST`、`BG_PYTHON` 可指定数据路径和 Python。训练期间使用单独的 Val 目录或 BG_VAL。没有验证集时只保存 latest.pt，不自动用 Test 选轮。评测优先使用 best.pt，缺少时回退到 latest.pt。
- 运行目录为 `OUT/数据集/seed_种子/bg_hue_retrieval/组名/`。续训保持相同的组名、种子、路径、损失和训练计划。已经完成的组不用再跑。要重开训练请使用新的 OUT。
- Real 默认全图、batch 1、1500 轮，设有验证集时每轮验证，LOLv2-Real 输出乘 0.8。Syn 全图、batch 1、500 轮，标准 RGB 评测。v1 使用 256 裁剪、batch 8、1500 轮，eval15 使用 GT-mean。Syn 和 v1 默认每 10 轮验证。
- 沿用原亮度先验训练损失与学习率 0.0001。Hue 辅助项默认 `--prior-weight 0.01`。可用 `--prior-weight 0` 关闭附加监督，关闭后 Hue 仍通过恢复损失学习。Real 默认关闭 L1、SSIM 和边缘损失，保留 RGB/HVI 感知损失，需有原项目使用的 VGG 权重。首次使用 LPIPS 也需相应的权重。

## 1. 三路信息怎样检索

保留原始 HVI 编解码的 MaxRGB 坐标。改变的是 I 分支读取的特征，主干残差仍叠加到原始 HVI，避免给解码器一个不可逆的混合坐标。这里的原始亮度 M 指 RGB 最大通道，输入为 [0,1] 的 sRGB。

1. 从 RGB 提取 M、最小值 m 和 I₂ = sqrt(0.299 R² + 0.587 G² + 0.114 B²)。
2. 沿用 [LightPrior](bg_light_cues.py) 的三个归一化颜色分量和饱和度，两层逐点卷积得到 8 通道 Hue 特征 P。用已有读出头得到 J = m + (M − m) × sigmoid(readout(P))。训练时用 GT 的 CIE L* 邻域相对反差监督 J。推理只需低光 RGB。
3. 对 M、J、I₂ 分别使用同一个 3×3 卷积，J 这一路额外加入 P 的投影。把三路各 8 通道的特征先拼成 24 通道，再从局部 3×3 上下文和全图均值生成查询。训练时若裁剪，全图均值指当前裁剪。分组 1×1 卷积为每一路独立生成键。
4. 每个像素只在三路之间计算余弦相似度，经温度 0.35 的 softmax 得到三个连续权重。用同一组权重混合三张候选亮度图和三组特征。检索亮度 A = w_max M + w_hue J + w_i2 I₂。亮度入口为原来的 IE_block0(A) 加混合特征的 1×1 残差投影。残差投影从零初始化，A 从第一步起就参与恢复。
5. 中性灰的三种标量亮度相同。权重即使变化，A 也不变。权重只能解释这条检索路径，不能代表整张图的输出贡献。

## 2. 如何改变粗细校正的输入

`retrieve` 直接调用原 `max_additive` 路径。D 表示主干 HVI 初稿，C 表示粗校正后的状态。原粗头读取 [低光 HVI, D − 低光 HVI]，原细头读取 [低光 HVI, C − 低光 HVI]。

`shared` 和 `decoder` 改用以下输入。

- 粗头和原亮度辅助卷积读取 [D, M, A, 相对曝光变化]，共 6 通道，做 2×2 平均池化。相对曝光变化取 (d − M) / max(d + M, 2/255)，d 是截到 [0,1] 的初稿亮度。这样 d 与 M 采用相同定义，A 单独用于补充其他颜色通道的信息。该值描述网络相对输入做了多少调整，不能直接判断调整是否正确。
- 粗头沿用加性 I 和 HV 残差及原亮度上采样。细头在原分辨率读取 [C, P]，共 11 通道，只预测两通道 HV 残差，不再直接拼入原始 HVI。P 是前端对低光 RGB 编码一次得到的 Hue 特征，梯度从入口和校正处共同回传。

## 3. 为什么再改解码器

`decoder` 在 1/8 分辨率的第 4 层和 1/2 分辨率的第 6 层复用同一结构，两层各有参数。编码器、LCA2 跳连和 I_LCA5 旁路均保留。没有叠加 BG Local Response、末端局部亮度重分配或额外第二次注意力。

- 先执行原 I_LCA，得到读取过颜色信息的亮度特征。将 M 和 A 池化到当前尺度，分别与各自的 3×3 背景计算相对反差。用 M、A 和两者的反差差值生成空间调制量，乘到亮度特征的低维投影上，残差加回。
- 把更新后亮度的投影和同尺度 Hue 特征的投影逐点相乘，生成一条给 HV 的消息。将消息加到原 HV_LCA 的亮度输入，使其同时影响键和值。两处新输出投影均零初始化，因此在相同随机种子下 decoder 和 shared 初始输出一致。

该设计借鉴 [SIR-HVINet 的 DPCCA 与 ABR](https://doi.org/10.1145/3767308.3835753) 中跨支路交互后再做条件细化的方式，也参考 [TPCNet 的前向实现](https://github.com/2020shijingyi/TPCNet/blob/main/arch/TPCNet_arch.py#L589-L664) 中两个分量联合引导颜色恢复的思路。这里的 Hue 来自可见光颜色组成，没有引入模拟红外和显式反射率分解。Hue 特征不等同于反射率。

## 查看检索是否退化

每轮的 `metrics.jsonl` 记录训练样本的统计量。后缀为 max、hue、i2，顺序固定。

- `w_max`、`w_hue`、`w_i2` 表示三路平均检索权重。
- `spatial_std_*` 对每个样本计算空间标准差后取平均。`image_std_*` 统计样本平均权重的波动，包含该轮内参数更新和数据增强的影响。
- `route_over_95` 表示任一路权重大于 0.95 的像素比例。接近 0 仍可能是几乎固定的混合。需结合图内、图间波动和候选亮度差一起看。`prior_loss` 是未乘权重的 Hue 辅助损失。

固定检查点后可从 `_, _, cue = model.input_features(low)` 读取 `cue.weights`、`cue.candidates` 和 `cue.light`，分别为三路逐像素权重、候选亮度和融合亮度。

```bash
python -m unittest discover -s tests -p 'test*bg_hue_retrieval.py' -v
```
