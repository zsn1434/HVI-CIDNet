# V4 本地颜色校正与跨曝光检索

本实验提供 `own` 与 `A_max` 两个全网训练入口。以 [V4 提交 2c642e5](https://github.com/zsn1434/HVI-CIDNet/tree/2c642e52910f400823d7d3029a5a89c0df5830df) 为基础。请在仓库根目录运行下文命令。

- `experiments/bg_v4_chroma.py` 定义两版模型及训练入口。
- `experiments/run_bg_v4_chroma.sh` 选择版本、数据集、训练、续训和测试。
- `tests/test_bg_v4_chroma.py` 检查原模型兼容性、无效匹配和反向传播。
- `experiments/README-bg-v4-chroma.md` 说明实验。

## 要回答的问题

低光输入经 V4 主干和粗校正后，亮度恢复到一定程度，颜色比例仍可能不准确。原细校正只看到粗结果。两个版本都让模型能参考该位置原来的曝光条件，再判断应该怎样调整颜色。检索版还可以查看同图较亮处的粗颜色。

| 方案 | 额外读取的信息 | 如何限制改动 |
|---|---|---|
| own | 本地低光 I₂、相对反差、粗结果 I₂ 和粗结果 RGB 占比 | 原始亮度极低时减弱更新，亮区也减弱 |
| A_max | 上述本地颜色与亮度、较亮候选的粗色及其差异、候选离散度和曝光差。反差用 MaxRGB 计算 | 候选不相似、意见分歧大时减弱更新 |

两版都保留 V4 的 I₂ 标量调整、I 和 HV 首层补充特征、原始 LCA 和 I_LCA5 旁路。两个原校正头的原图直连槽保持为零。粗头更新亮度及色度，原细头和新增头并行更新色度。新增头输出层零初始化，加载相同 V4 权重时首次输出与原模型一致。新增头不写 I 通道，解码限幅仍可能改变最终 RGB 的测量亮度。

## 实现细节

1. 以 10×10 像素为一块。通过四个 5×5 子块的平均 RGB 计算块均值和相对反差。每块的 I₂ 对平均 RGB 作二阶加权，亮度权重为 0.299、0.587、0.114。粗颜色由粗 HVI 在关闭评测增益的条件下解码，再对区域 RGB 均值按三通道之和归一化。
2. `own` 直接把本地粗色放进两个颜色槽，候选色差、离散度、曝光差通道填零。它不执行候选搜索。本地有效强度从 1 至 5 个码值线性上升，之后再按亮度抑制过亮区域的更新。
3. `A_max` 只在低光输入里查找位置。候选 MaxRGB 至少达到 max(1.25 × 本地 MaxRGB + 2/255, 6/255)，小于 0.98，且与本地网格中心相距至少 20 像素。按 RGB 占比、四子块相对反差和空间距离计算相似度，取最多 4 个有效候选，用距离的负数做 softmax 加权。颜色值从这些位置的粗校正结果中取。无有效候选或可信度低于 0.2 时该网格的新增更新为零。插值及相邻格卷积仍允许周围区域影响边界。候选选择停止梯度，粗颜色的读取和融合保留梯度。分块计算相似度以降低峰值显存，计算量仍随区域数近似平方增长。
4. 两版用相同的 15 通道小网络，依次为 3×3 卷积 15→24、SiLU、1×1 卷积 24→16、SiLU、1×1 卷积 16→3。前两路输出 HV 校正方向，第三路输出 sigmoid 门控。乘以 0.1、门控与区域权重，双线性上采样，再乘原有 HVI 的亮度收缩半径。合并后只进行一次最终解码。非整十尺寸在右侧和底部复制边缘，插值后裁回。
5. 两版各增加 3,715 个可训练参数，总参数 2,273,019。检索使用 PyTorch，在当前设备执行。没有额外匹配监督，无需 GT 检索。两版的置信度与反差定义也不同，直接对比衡量两个完整方案。

## 运行

使用已有 HVI-CIDNet 环境即可。选择与显卡匹配的 PyTorch、torchvision，脚本默认优先使用 CUDA。首次运行 VGG19 感知损失、可选 AlexNet LPIPS 时需要相应的预训练权重。数据集及模型权重不包含在包中。

LOLv2-Real 与 Synthetic 使用 Train、Val、Test 下的 Low 和 Normal，或 low 和 high。LOLv1 可使用 our485、eval15。Val 可省略，届时只保存 latest.pt。通过 BG_TRAIN、BG_VAL、BG_TEST 可单独指定目录。不要将 Test 或 eval15 用于选轮。若指定 BG_VAL 为测试集，将有选轮偏差。

### 同种子从零开始

```bash
RUN=experiments/run_bg_v4_chroma.sh
DATA=/path/to/LOLv2-Real
OUT=./results/v4_chroma
export BG_SEED=1140625143
bash "$RUN" own train real "$DATA" "$OUT" --lpips
bash "$RUN" A_max train real "$DATA" "$OUT" --lpips
```

第二组种子可设为 2009891128。将 real 换为 v1 或 syn，并改成对应的数据路径。输出目录为 OUT/数据集/seed_种子/bg_v4_chroma/组名。

### 从同一份 V4 权重开始

```bash
for group in own A_max; do
  bash experiments/run_bg_v4_chroma.sh "$group" train real /path/to/LOLv2-Real ./results/v4_warm \
    --init-v4 /path/to/bg_dual_structure/best.pt --lpips
done
```

也可以改用 `--init-i2-no-obs /path/to/i2_no_obs/best.pt`。两种初始化均仅加载模型参数。只接受对应实验的完整 checkpoint。上次短训的单独输入头与校正头不能单独当作 V4 checkpoint。

### 续训与测试

```bash
bash experiments/run_bg_v4_chroma.sh own resume real /path/to/LOLv2-Real ./results/v4_chroma --lpips
bash experiments/run_bg_v4_chroma.sh own eval real /path/to/LOLv2-Real ./results/v4_chroma --lpips
```

续训保持种子、数据和训练参数一致，去掉初始加载参数。测试优先选择 best.pt，缺失时使用 latest.pt。

## 训练口径与验证

默认沿用 V4 的数据增强、双域目标及优化设置。Real 为整图 batch 1、1500 轮、仅感知损失，评测增益 0.8。Synthetic 为整图 batch 1、500 轮。LOLv1 为 256 裁剪、batch 8、1500 轮、GT-mean。裁剪训练时 A_max 在当前裁剪内检索，整图测试时在当前整图内检索。两个版本都默认全网更新，没有 C 辅助标签。

此前 25.4149 和 25.3970 dB 来自冻结 V4、仅训练新增头 240 步的 43 场景诊断。完整训练沿用原 V4 目标，并非复制此前缓存短训流程。单元测试采用 PyTorch 2.7.1 CPU。加载种子 713 的旧短训权重对 00696、00757 实图交叉核对，两组 PSNR 相对旧记录差异均小于 0.00001 dB。未进行完整训练或 CUDA 基准。

```bash
python -m unittest discover -s tests -p 'test_bg_v4_chroma.py' -v
```
