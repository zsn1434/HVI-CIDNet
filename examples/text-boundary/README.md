# 字体边界推理对照

用相同的低光输入对比原版 CIDNet 与对称版 BG Exposure，观察提亮后细笔画、笔画间隙与背景的分界。

[下载推理包](./text-boundary-inference.zip)（约 8.3 MB）。包含 17 组输入、参考图、CIDNet 推理结果、裁剪坐标和对比脚本。本文方法一列由你的模型权重生成。

## 运行

在 HVI-CIDNet 仓库根目录，使用训练时的 Python 环境执行。将命令中的 `best.pt` 路径换成完整组 `bg_exposure_symmetric` 的训练 checkpoint。

```bash
unzip examples/text-boundary/text-boundary-inference.zip
python text-test/compare.py \
  --checkpoint /path/to/full/best.pt \
  --only passage-ev5 passage-ev6 clock
```

省略 `--only` 可跑完 17 组。脚本默认优先使用 CUDA，也可加 `--device cpu`。输出位于 `text-test/bg-results/<样例名>/`，可用 `--out` 修改。

| 文件 | 内容 |
| --- | --- |
| `ours.png` | 本文方法的完整推理图 |
| `full.png` | CIDNet、本文方法、参考图的全图对比 |
| `detail.png` | 三幅结果在同坐标裁切并用最近邻放大的细节对比 |

## 样例

| 样例 | 来源 | 观察位置 |
| --- | --- | --- |
| `clock` | LOLv2-Real 00748 | 电子钟数字 0 的左竖笔与内部暗区 |
| `discount` | LOLv2-Real 00698 | 红底广告牌上的小字 |
| `passage-ev{4,5,6}` | 合成低光 | “通”字走之旁的连续性与相邻暗区 |
| `exit-ev{4,5,6}` | 合成低光 | “出口”的空心轮廓 |
| `segment-ev{4,5,6}` | 合成低光 | 数字 88 的发光笔画与断口 |
| `matrix-ev{4,5,6}` | 合成低光 | 点阵 E8 的点间空隙 |
| `shadow-ev{4,5,6}` | 合成低光 | 阴影中的“照明”笔画 |

合成样例在模拟线性光下采用 −4、−5、−6 EV 三档曝光，加入泊松散粒噪声和高斯读出噪声，再转换为 8 位 sRGB。真实样例来自 [LOLv2-Real 测试集镜像](https://github.com/tianzhiya/SELL/tree/b466d2acb2ee17c8dc82abc4294836a1f917c92c/datasets/LOLv2/Real_captured/Test)。

两边推理统一采用 LOLv2-Real 的 `gated2` 设置，内部 `alpha=0.8`，关闭 GT-Mean。预置基线结果使用 [CIDNet 的 `best_PSNR.pth` 权重](https://github.com/Bavan2002/HVI-CIDNet/blob/8fc6a6a16ff15c16f5b5239b79a09b1095c6b880/weights/LOLv2_real/best_PSNR.pth)。

用于答辩时，先在全图确认可读性，再在局部对照图检查同一笔画和暗隙是否更接近参考图。合成样例标为“合成低光测试”。三联图用于展示完整模型的效果，DVG 的单模块贡献对应观测分支消融。
