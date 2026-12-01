# AF-wide 主干实验 AT–AX

五个入口分别实现方案①至⑤，默认从头训练。先用同一划分、种子和训练预算跑 AF-wide、AT、AU，再按需要单独跑 AV、AW、AX。所有版本都支持独立训练、续训、评测和从 AF-wide 权重初始化。

| 方案 | 训练入口 | 实际总参数 | 相对 AF-wide | 核心改动 |
|---|---|---:|---:|---|
| 对照 | [af_wide](af_wide.py) | 2,261,095 | 0 | 解码结束后依次执行半分辨率粗校正和全分辨率细校正 |
| ① | [at](at.py) | 2,376,727 | +115,632 | 将粗校正移入解码器，在 1/4 和 1/2 尺度向后续 I、HV 特征反馈当前增强结果 |
| ② | [au](au.py) | 2,291,482 | +30,387 | 用三张软区域图分别计算通道注意力，接通 1/4 编码到瓶颈及解码亮度路径 |
| ③ | [av](av.py) | 2,290,467 | +29,372 | 用配对的 Haar 分解、可学习提升与逆变换替换两路 1/2 ↔ 1/4 采样层 |
| ④ | [aw](aw.py) | 2,308,651 | +47,556 | 先更新 I，再按 HVI 半径变化更新色度参考值，随后预测颜色修正 |
| ⑤ | [ax](ax.py) | 2,401,267 | +140,172 | 以整图曝光场预测大范围亮度变化，以局部解码器恢复细节 |

参数按默认模型的 `sum(p.numel() for p in model.parameters())` 统计，AV 的增量已扣除被替换的四个采样层。TPCNet Real 的 YCbCr 配置为 2,617,563 个参数。Real 的 PSNR、SSIM、LPIPS 需要用正式训练得到的权重测量。[TPCNet Real 配置](https://github.com/2020shijingyi/TPCNet/blob/main/option/TPCNet_LOLV2_R.yml)

## 开始训练 LOLv2-Real

在仓库根目录运行以下 Bash 命令。数据按 `Real_captured/{Train,Val,Test}/{Low,Normal}` 摆放，每个划分内图像成对。已有训练划分时沿用 AF-wide 的设置；只有官方 Train/Test 时可从 Train 固定留出 Val。云环境 Python 可用 `source /workspace/.hvi-venv/bin/activate`，已缓存的感知模型权重可通过 `export TORCH_HOME=/workspace/.cache/hvi-torch` 使用。

```bash
REAL=./datasets/LOLv2/Real_captured

train_real() {
  local model="$1" run_dir="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "results/real/$run_dir" \
    --eval-protocol lolv2-real --epochs 1500 --crop 400 --batch-size 8 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --lr 0.0001 --seed 42 --eval-every 10 "$@"
}

train_real at at    # ① 逐尺度校正
train_real au au    # ② 区域交互
train_real av av    # ③ 配对跳连
train_real aw aw    # ④ 亮度引导色度更新
train_real ax ax    # ⑤ 整图曝光场
```

每条命令对应一次独立实验。对照为 `train_real af_wide af_wide`。Real 的基础目标使用 RGB 和 HVI 域的 VGG 感知损失，两域的 L1、SSIM 和边缘权重均为 0。AX 另有曝光场辅助损失。Real 验证和测试统一用 `gated2`、内部增益 0.8，关闭 GT-Mean。LPIPS 可在最终评测时计算。

## 续训、热启动和测试

```bash
# 从上一次中断的 epoch 继续，保持原实验参数、计划总轮数和输出目录
train_real at at --resume

# 用已训练好的 AF-wide 初始化独立实验，优化器、调度器和轮次从头开始
train_real aw aw_from_af --init-af-wide results/real/af_wide/best.pt

# 用 Val 上 PSNR 最优的同一个 checkpoint 测官方 Test 的三项指标
MODEL=at
python -m "experiments.$MODEL" eval \
  --checkpoint "results/real/$MODEL/best.pt" --val-dir "$REAL/Test" \
  --eval-protocol lolv2-real --lpips
```

`--init-af-wide` 接受 `experiments.af_wide` 训练器生成的 `best.pt` 或 `latest.pt`；加载前会严格验证来源及源模型权重，目标网络复用同名层，新层单独初始化。各版连线不同，热启动后的首个输出可能变化。原版 CIDNet 的纯 state_dict 使用 `--init`。这两个选项与 `--resume` 三选一。训练器保存 `latest.pt`、按 Val PSNR 选出的 `best.pt` 和逐轮 `metrics.jsonl`。消融模式保存在 checkpoint，独立评测时自动恢复；若输出目录用了自定义名称，相应修改测试命令中的路径。

LOLv1 和 LOLv2-Syn 的裁剪、损失权重及启动命令见[当前 LOL 训练与评测配置](README.md#当前-lol-训练与评测配置)。小规模 CPU 数据可用 `--device cpu --workers 0 --crop 32 --batch-size 1 --epochs 1` 检查流程。

## 各方案改了什么，怎样做对照

**AT · 当前增强结果反馈到下一尺度。** 1/4 尺度合并两路 72 通道特征，预测三通道残差；1/2 尺度先预测增量，再使用 AF-wide 的 48 通道粗头校正。两处都把低光 HVI 与当前增强 HVI 投影回两路特征。全分辨率累加输出层增量并执行 16 通道细头。训练只监督最终输出。`--no-feedback` 保留三次残差预测和粗、细头，切断两处反馈，检验中间预测是否有助于下一层。

**AU · 不同区域分别计算 I/HV 的通道关系。** 编码、解码各有一个路由器，在 1/4 尺度读取 C 的四种低光局部统计量与两路特征幅值。对三个软区域分别计算加权余弦注意力，并按每个位置的权重混合输出。两路编码交互后的特征可进入深层，I_LCA5 的输出也可进入下一级解码，三个连接系数由零开始学习。`--region-mode links` 检验只接通已有路径的收益；`uniform` 使用等权区域并保留区域值投影，检验按位置分区的作用。

**AV · 编码分解与解码逆变换配对。** 每路 36 通道半分辨率特征拆成 36 通道低频和 108 通道方向细节。先用低频预测细节，再用剩余细节更新低频；对应逆变换复用同一套权重。解码时根据深层 I/HV 联合修正细节，再与低频合成。关闭深层修正时，分析与合成算子本身能数值重建原特征。`--bands fixed` 使用固定 Haar、原样传递高频系数；`haar-detail` 在固定 Haar 基础上学习细节修正。三组都训练低频主路径。

**AW · 增强亮度后校准色度坐标。** 设旧色度向量为 `u=(H,V)`，HVI 半径系数为 `r(I) = (sin(π·clip(I,0,1)/2) + 1e-8)^k`。实现使用 `u + u·(r(I_new)-r(I_old))/max(r(I_old),0.1)` 更新参考色度，再叠加学习得到的颜色增量。分母下限保护极暗块，亮度无变化时原样传递。半分辨率亮度及粗头先确定当前状态，校正后的色度和亮度增量反馈给 HV 特征；全分辨率先更新亮度，再计算颜色输出，细头更新也使用同一公式。`--chroma-mode learned` 关闭解析坐标更新，两级特征引导和学习容量保持一致。

**AX · 整图预测曝光、局部恢复细节。** 将低光整图缩放到 64×64，预测 16×16 的 I 改变量场；按随机裁剪框的整图坐标对齐到 1/4、1/2 和最终输出。整图辅助目标为先逐像素计算 `maxRGB(GT) − maxRGB(low)`，再缩小到目标网格。局部 I 残差经 AF 粗细头更新后，减去其 17×17 局部均值，再加回曝光场；HV 沿用 AF 的校正。训练时 GT 只参与构造监督，推理只输入低光 RGB。`--intensity-mode additive` 允许局部预测承担全部频段；`--context-mode crop` 改用当前裁剪估计曝光场；`--field-weight 0` 关闭场的辅助监督，默认权重为 0.1。

```bash
train_real at at_no_feedback --no-feedback
train_real au au_links       --region-mode links
train_real au au_uniform     --region-mode uniform
train_real av av_fixed       --bands fixed
train_real av av_haar_detail --bands haar-detail
train_real aw aw_learned     --chroma-mode learned
train_real ax ax_additive    --intensity-mode additive
train_real ax ax_crop        --context-mode crop
```

消融使用独立输出目录，续训时带上最初的消融参数。数值测试可在仓库根目录运行 `python -m unittest discover -s tests`。
