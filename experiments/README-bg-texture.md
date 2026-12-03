# BG 跳连纹理恢复实验

| 入口 | 跳连纹理修正 | 总参数 | 较 BG Upgrade 增加 |
|---|---|---:|---:|
| `experiments.bg_upgrade` | 原融合 | 2,487,855 | 0 |
| `experiments.bg_texture` | 仅 I 路 | 2,490,076 | 2,221 |
| `experiments.bg_texture_ihv` | I、HV 两路独立修正 | 2,493,377 | 5,522 |

## 修正放在哪里

先在半分辨率跳连中完成 BG Upgrade 的浅深特征融合。设浅层特征为 S，已融合特征为 F，H 表示从每个通道的非重叠 2×2 块中减去该块均值。进入上采样前，将 F 更新为 `F + tanh(a) × H(w × H(S − F))`。w 是逐位置、逐通道的门控，a 是每条路径各自的可训练标量，初始为零。

- I 路门控读取亮度方向响应、亮度观测分歧和候选纹理幅度。
- HV 路使用独立门控，读取色差方向响应、色差观测分歧和候选纹理幅度。
- 门控后再减一次块均值，因此新增修正在这一层各通道的 2×2 块均值为零。最终 RGB 的底色变化需要在输出图上测量。

## LOLv1 配对实验

在仓库根目录运行。各数据划分使用配对的 `Low/Normal` 或 `low/high`。三个实验从同一个 LOLv1 `bg_upgrade` checkpoint 初始化，使用相同种子和训练预算。示例给出 100 轮微调预算，用独立 Val 选取 checkpoint。热启动从模型权重开始，重新初始化优化器和调度器。

```bash
LOLV1=./datasets/LOLv1
BG_WEIGHTS=./results/lolv1_current/bg_upgrade/best.pt
OUT=./results/lolv1_bg_texture

train_texture() {
  local model="$1" tag="$2"
  shift 2
  python -m "experiments.$model" train \
    --train-dir "$LOLV1/Train" --val-dir "$LOLV1/Val" --out "$OUT/$tag" \
    --init-bg-upgrade "$BG_WEIGHTS" --seed 42 --epochs 100 --eval-every 5 \
    --crop 256 --batch-size 8 --lr 0.0001 \
    --l1-weight 1 --ssim-weight 0.5 --edge-weight 50 \
    --hvi-weight 1 --perceptual-weight 0.01 --eval-protocol lolv1 --gt-mean "$@"
}

train_texture bg_texture control --disable-texture
train_texture bg_texture texture_i
train_texture bg_texture_ihv texture_i_hv
```

`--disable-texture` 让控制组沿原 BG Upgrade 路径微调相同轮数。评测时模型会从 checkpoint 读取这个开关。若起始权重使用了非默认的 `--beta-mode` 等模型开关，三个训练命令都要使用相同的取值。续训时用原训练命令中的同一入口、目录与参数，将 `--init-bg-upgrade "$BG_WEIGHTS"` 换成 `--resume`。

```bash
eval_texture() {
  local model="$1" tag="$2"
  python -m "experiments.$model" eval \
    --checkpoint "$OUT/$tag/best.pt" --val-dir "$LOLV1/Test" \
    --eval-protocol lolv1 --gt-mean --lpips
}

eval_texture bg_texture control
eval_texture bg_texture texture_i
eval_texture bg_texture_ihv texture_i_hv
```

在固定的 LOLv1 裁块上对比三组预测与 GT。纹理区看去局部均值后的亮度误差，红蓝色块看平均色差，暗平坦区看噪声起伏。保持裁块位置与评测设置一致。若把实验迁到 LOLv2-Real，三组都用同一份 Real 起始权重与训练配置，评测使用 `--eval-protocol lolv2-real` 并关闭 GT-Mean。
