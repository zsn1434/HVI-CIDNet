# BG 的三项独立升级与合成版

| 训练入口 | 改动 | 总参数 | 较 BG 增加 |
|---|---|---:|---:|
| `experiments.bg` | 原 BG | 2,475,203 | 0 |
| `experiments.bg_encoder` | 在 1/4 编码传播中增加细尺度方向证据和邻域支持 | 2,475,215 | 12 |
| `experiments.bg_decoder` | 在 1/2 跳连处分别评估 I、HV 的浅层特征和深层预测 | 2,483,075 | 7,872 |
| `experiments.bg_coarse` | 让半分辨率粗亮度修正直接读取 BG 的双观测 | 2,478,051 | 2,848 |
| `experiments.bg_upgrade` | 合成三项，并把编码端的方向证据同步送入跳连与粗亮度头 | 2,487,855 | 12,652 |

参数由完整模型实例统计。四版均低于 TPCNet Real 的 2,617,563 参数。三项独立入口和合成入口各自保存 checkpoint。

基于合成版的「仅补亮度纹理」和「分别补亮度、色度纹理」见 [BG 纹理恢复实验](README-bg-texture.md)。

## 修改位置

**编码版。** 原 BG 的两组对角均值会将某些竖条纹和均匀区域映射到相同的观测。从 2×2 RGB 的四个像素先计算 AY 亮度及两个色差，再比较左右梯度和上下梯度。在每个方向上，取同号梯度的较小幅度，并保留原位置响应和 3×3 邻域平均。在 1/4 特征层将这些方向证据转成额外的边缘权重。两次传播的步幅和对称邻接关系沿用 BG。

**解码版。** 保留 BG 的深层半分辨率预测和跳连融合公式。在 I、HV 两路各自用一个共享评分器，对浅层跳连和深层预测分别打分。评分器读取候选特征、候选的局部起伏、两组观测的均值及分歧。两个候选的分差修正原门控的 logits，输出仍是逐位置、逐通道的保留比例。评分头末层零初始化。局部统计调制参考了 IAFMNet 的信息感知思路。这里用局部绝对偏差，评分由增强目标训练。[IAFMNet，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_IAFMNet_Information-Aware_Feature_Modulation_for_Efficient_Super-Resolution_CVPR_2026_paper.pdf)

**粗亮度版。** 原粗校正后增加一条半分辨率 I 修正。它直接读低光 I、主干 I 残差、原粗校正后的 I 残差，以及两份低光观测的亮度均值、分歧和两个方向的共同边缘。带空洞的深度卷积汇聚区域上下文，输出一张额外的亮度修正图，放大后送入原细头。修正头末层零初始化。设计沿用 FiDeSR 对大范围调整和细节恢复分工的思路。[FiDeSR，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_FiDeSR_High-Fidelity_and_Detail-Preserving_One-Step_Diffusion_Super-Resolution_CVPR_2026_paper.html)

**合成版。** 编码端的方向响应同时进入 I/HV 跳连评分和粗亮度修正，因此两处能够直接访问同一份边缘证据。校正后的 HVI 仍用输入的 β 转回 RGB。[实现](bg_upgrade.py)

## LOLv2-Real 训练

从仓库根目录运行。将 `REAL` 换成含 Train、Val、Test 的实际目录，每个划分使用配对的 `Low/Normal` 或 `low/high`。示例用 BG 的 Real 训练配方，验证和测试内部乘 0.8，GT-Mean 关闭。先用同一配方对比结构，再单独调整损失。

```bash
REAL=./datasets/LOLv2/Real_captured
OUT=./results/real_bg_upgrades

train_real() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$REAL/Train" --val-dir "$REAL/Val" --out "$OUT/$tag" \
    --crop 400 --batch-size 8 --epochs 1500 --eval-every 10 --lr 0.0001 --seed 42 \
    --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
    --eval-protocol lolv2-real "$@"
}

train_real bg bg
train_real bg_encoder encoder
train_real bg_decoder decoder
train_real bg_coarse coarse
train_real bg_upgrade combined
```

四个升级入口可以传入 `--init-bg /path/to/bg/best.pt`，从原 BG 的 runner checkpoint 热启动。热启动只加载模型权重，新建优化器和训练计划。需要恢复训练时，使用原入口、原配置和原输出目录，移除初始化选项并加 `--resume`。如使用非默认 β 模式，热启动时也明确传入对应的 `--beta-mode`。

用同一 Val 规则选出各自的 `best.pt` 后，在独立 Test 上评测。

```bash
eval_real() {
  local model="$1" tag="$2"
  python -m "experiments.$model" eval \
    --checkpoint "$OUT/$tag/best.pt" --val-dir "$REAL/Test" \
    --eval-protocol lolv2-real --lpips
}

eval_real bg bg
eval_real bg_encoder encoder
eval_real bg_decoder decoder
eval_real bg_coarse coarse
eval_real bg_upgrade combined
```

## 消融对照

| 命令 | 检验内容 |
|---|---|
| `train_real bg_encoder encoder_uniform --uniform-edges` | 在编码端将所有传播边的权重置为 1 |
| `train_real bg_decoder decoder_blind --blind-skip` | 跳连门控仍可读取候选特征和观测均值，将双观测分歧清零 |
| `train_real bg_coarse coarse_blind --blind-exposure` | 同容量的粗亮度修正，清零所有直接输入该头的观测线索，保留 I 状态和残差信息 |
| `train_real bg_upgrade combined_blind_exposure --blind-exposure` | 保留合成版编码和跳连的观测条件，检验粗亮度头直接读取这些观测的收益 |

SID 训练可使用 `--eval-protocol plain` 和可选的 `--preclamp-i-weight`。[BG 的 SID 配对方式和训练配置](README-bf-bg.md#bg-的-sid-训练与黑图修复)
