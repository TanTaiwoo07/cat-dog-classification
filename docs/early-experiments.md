# 早期实验与离线演示

[返回项目首页](../README.md) · [三平台安装说明](../README.md#复现步骤) · [当前消融实验](../results/ablation/summary.csv)

这一阶段用预训练 ResNet18 评估图像扰动和拒绝预测，并比较三层与八层 CNN 在两种训练规模下的表现。每个配置仅训练一次。后续的五种模型采用统一的训练方案，成绩单独汇总。

## 打开演示

下载仓库后在浏览器中打开 [results/demo.html](../results/demo.html)。选择图片、条件和强度即可看原图与扰动图，拖动阈值可查看当前图片是否需要人工复核，以及测试集上的覆盖率和接受后错误率。页面内嵌了预览图和实测结果，可以离线打开。

## 复现早期实验

在项目根目录运行。下列命令适用于 macOS 和 Linux。Windows PowerShell 用户请把 `./.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`。准备过完整数据可跳过 `pet_data.py`。重新训练会更新早期实验结果。

```bash
./.venv/bin/python predict.py
./.venv/bin/python pet_data.py
./.venv/bin/python experiment.py
./.venv/bin/python train_cnn.py
./.venv/bin/python train_cnn_optimized.py
./.venv/bin/python demo.py
```

- `predict.py` 默认预测项目中的 `cat.png`。要换图，把路径放在命令末尾，例如 `./.venv/bin/python predict.py "/你的照片路径/dog.jpg"`。首次运行若本地没有权重，Torchvision 会下载权重。
- `pet_data.py` 首次会从官方来源下载 Oxford 图片、标注和四个卡通图标。准备好 `data/manifest.csv` 后，评估和训练可分别运行。素材需要约 800 MB 下载空间，解压也会占用磁盘空间。
- `experiment.py` 用同一个预训练模型评估原图、困难样本和受控扰动。`train_cnn.py` 分别训练两组小 CNN，并在同一批 200 张原图上测试。
- `demo.py` 从已生成的 CSV 和模型输入预览图制作页面。如果重新跑了评估或训练，再运行一次即可更新演示。

## 实验记录

| 文件 | 用途 |
|---|---|
| `data/manifest.csv` | 查原图 ID、真实标签、数据划分、路径和来源 |
| `results/predictions.csv` | 看每张图、每种条件的模型预测、置信度和对错 |
| `results/metrics.csv` | 按分组比较样本数、准确率、平均最高组分数及相对原图变化 |
| `results/risk_coverage.csv` | 查看每个阈值的接受数、错判数、覆盖率和接受后错误率 |
| `results/training_history.csv` | 比较两组 CNN 每轮的训练损失和验证准确率 |
| `results/cnn_test_metrics.csv` | 查看两组 CNN 选中的轮次和对同一批测试原图的准确率 |
| `results/cnn_test_predictions.csv` | 查两组 CNN 对每张测试原图的最终预测 |
| [代码详解.md](../代码详解.md) | 逐步核对关键函数、张量形状、计算方法和复现自测 |
| [7分钟答辩.md](../7分钟答辩.md) | 早期 ResNet18 演示讲稿。新版答辩见 [PPT 备注与 PDF](../docs/presentation/) |

## 预训练 ResNet18 实测结果

| 测试条件 | 正确 / 评估条数 | 准确率 | 平均最高组分数 |
|---|---:|---:|---:|
| 未扰动 | 174 / 200 | 87.0% | 89.7% |
| 重遮挡 | 90 / 200 | 45.0% | 80.0% |
| 重模糊 | 38 / 200 | 19.0% | 71.3% |
| 重噪声 | 118 / 200 | 59.0% | 83.0% |
| 背景全灰 | 168 / 200 | 84.0% | 89.7% |
| 黑白 | 172 / 200 | 86.0% | 90.8% |
| 侧脸 | 6 / 8 | 75.0% | 90.6% |
| 卡通 | 0 / 4 | 0.0% | 88.7% |

验证集最高覆盖率为 1,291 / 1,680（76.8%），未达到 80% 的目标，正式结果按规则回退到 **0.0%** 阈值。预测为“其他”的版本仍进入人工复核。测试集接受 2189 / 2800 条，覆盖率 78.2%，其中错判 224 条，接受后错误率 10.2%。演示里的滑块用于探索这个取舍，正式结果使用回退值。

同一批原图上的训练对照中，每类 200 张的 CNN 为 108 / 200（54.0%，第 1 轮），每类 600 张的 CNN 为 105 / 200（52.5%，第 1 轮）。ResNet18 的原图结果为 174 / 200（87.0%）。

本次两组都在第 1 轮取得各自最高验证准确率。每类训练图片从 200 张增为 600 张后，验证准确率从 54.2% 升到 60.0%，同一测试集的准确率从 54.0% 变为 52.5%。两个测试分数都接近均衡数据上恒猜一类的 50%。这次训练对照说明验证结果、训练损失和测试结果都值得分别查看。

## 改进版 CNN 的复现实验

完整数据准备好后，运行 `./.venv/bin/python train_cnn_optimized.py` 即可从随机权重训练两组。再运行 `./.venv/bin/python demo.py`，离线页面底部会按训练规模并列展示新旧模型。原版权重和记录保留在 `results/`，新版存放在 `results/improved/`。

| 训练总量 | 原版测试 | 改进版测试 | 改进版验证集选中的轮次 | 猫答对数 | 狗答对数 |
|---|---|---|---|---|---|
| 400 张 | 108/200（54.0%） | 146/200（73.0%） | 40（76.7%） | 69/100 | 77/100 |
| 1,200 张 | 105/200（52.5%） | 169/200（84.5%） | 38（84.2%） | 90/100 | 79/100 |

两版使用相同的训练子集、120 张验证图、200 张测试图和 96 × 96 输入。改进版每组训练 40 轮，按验证准确率选权重，同分时选验证损失更低的一轮。训练准确率统计了训练过程中随机变换过的图片。验证和测试都使用固定预处理。每个配置只跑了一次，结果反映本次组合改动，无法单独确定各项改动的贡献。

`results/improved/training_history.csv` 记录每轮指标，`cnn_test_metrics.csv` 汇总成绩，`cnn_test_predictions.csv` 保存逐图预测。同目录下的两个权重文件使用 `train_cnn_optimized.ImprovedCNN` 加载。模型接收范围为 [0, 1] 的 RGB 张量，内部再缩放到 [−1, 1]。

## 素材来源

- 照片、物种标签与分割掩膜来自 Oxford-IIIT Pet。数据集页面列出 CC BY-SA 4.0 及原图版权说明。[Oxford-IIIT Pet 数据与许可](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- 四张卡通图来自 Twitter, Inc. 及其他贡献者的 Twemoji v14.0.2 图形，图形使用 CC BY 4.0。项目为透明图标加了白底和边距，原图链接记录在清单中。[Twemoji 图形许可](https://raw.githubusercontent.com/twitter/twemoji/v14.0.2/README.md)
