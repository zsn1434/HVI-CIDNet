# AF-wide 为什么改善低光增强？

## 研究动机（可用于论文初稿）

在初步的 LOLv2-Real 实验中，为 CIDNet 增加一个由低光输入和主干增强残差共同驱动的双尺度校正头后，PSNR 从 23.58 dB 升至 24.69 dB，SSIM 从 0.8645 升至 0.8760，LPIPS 从 0.1286 降至 0.1147。Real 训练仍在进行。在 Synthetic 上，仅加宽半分辨率粗头使 PSNR 从 26.34 dB 变为 26.21 dB，同时 LPIPS 从 0.0433 降至 0.0414。这些初步结果引出两个问题。其一，CIDNet 输出后还存在哪些可在新图像上预测的误差？其二，半分辨率与全分辨率校正分别消除了哪些误差？我们据此设计以下观测和对照。

## 观测与预测

1. **独立 CIDNet 的误差结构。** 在 Real Val 的固定图像上，用预测减 GT 得到 RGB 误差。对每张图按像素加权，将 MSE 精确拆分为整图各通道平均偏差的能量、块均值相对整图均值的能量、块内围绕块均值的误差能量。主分析选用 8×8 块，2×2 和 16×16 用于敏感性分析。比较实测区域项与图内随机置换误差向量所得的区域项期望。置换仅定义分析参照。若实测值更大，支持存在空间聚集的误差；其可预测性由冻结主干实验另行检验。
2. **同一 checkpoint 的校正过程。** 保存 AF/AF-wide 主干提议 P、粗校正后 C、完整输出 F。按相同解码协议读取每个阶段的全分辨率 RGB，对 P→C、C→F 分别计算上述三项误差的逐图下降量。正值表示改善。同时报告相对各项初始能量的降幅。分母很小的图单列，保留绝对变化。将独立 baseline B→P 单列，用于描述联合训练后主干输出的差异。以粗头主要改善区域项、细头进一步改善块内项为待检验预测；反向变化、两阶段作用相同和主要差异出现在 B→P 均应展示。
3. **冻结主干的输入对照。** 从同一独立 baseline 权重出发，冻结全部原模型参数，在 Train 使用相同损失、初始化、优化器和训练预算拟合校正头。在 Val 同图比较恒等输出、只读增强残差、读取低光 HVI 和增强残差三组。校正头两组参数量相同，均从训练开始使用对应输入。以最后两组的逐图 PSNR 差为主比较，同时报告 SSIM、LPIPS。若两头均优于原模型而彼此相近，证据支持残差再估计；若完整输入进一步稳定改善，则支持原图具有额外的校正价值。冻结条件下收益消失，应检验联合适配主干的作用。
4. **容量和尺度控制。** 对照只加宽粗头的 AF 与 AF-wide，固定训练步数和选模规则。同时用相近参数量、相同输入的单尺度校正头与双尺度头比较计算量和结果。只有最终双尺度优于单尺度、且阶段误差曲线显示分工时，才将尺度设计写为主要贡献。

## 分析约定

Real 固定 gated2、α=0.8、关闭 GT-Mean；Syn 固定 plain。按同一 Val 规则选定一个 checkpoint，同时报告三指标。已查看的汇总结果为探索性依据。以图像为配对单位报告均值差、改善图数与总图数，以及逐图配对 bootstrap 的 95% 区间；若已知同场景多张图，则按场景重采样。训练随机性用匹配种子的独立重复另报。机制在 Val 探索后，用未参与设计的留出数据或新重复检验。普通低光图的空间相关性、配准偏差和协议带来的系统性误差均可能产生区域误差，避免将置换差值直接解释为网络缺陷。

## 已有入口

```bash
python -m experiments.observe_af \
  --checkpoint results/real/af_wide/best.pt --baseline results/real/baseline/best.pt \
  --val-dir /path/to/LOLv2/Real_captured/Val --protocol lolv2-real --lpips \
  --csv results/real/af_wide_stages.csv
```

逐图 CSV 中的 global_bias、region8、high8 分别对应三项能量，permuted_region8 对应随机置换参照期望。脚本完成前两项观测的数据提取。冻结对照和同容量单尺度对照需要另行训练。

设计方法参考 K-Dense Scientific Agent Skills 的 [hypothesis-generation](https://github.com/K-Dense-AI/claude-scientific-skills/blob/c21d13b3cc2894680229ba9959a53281acb9200e/skills/hypothesis-generation/SKILL.md) 和 [scientific-critical-thinking](https://github.com/K-Dense-AI/claude-scientific-skills/blob/c21d13b3cc2894680229ba9959a53281acb9200e/skills/scientific-critical-thinking/SKILL.md)。
