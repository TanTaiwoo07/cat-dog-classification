# 猫狗图像分类

**在同一个八层卷积神经网络上，加入残差连接和 SE 通道注意力，能让它更准确地识别猫狗吗？** 我们从随机权重开始训练，在同一批 200 张测试照片上比较了 5 种结构，每种结构跑 5 个随机种子。普通八层 CNN 的平均准确率为 **84.7%**，加入两种模块后为 **82.8%**。这组数据只支持本次设置下的比较。

[上台版 PowerPoint](docs/presentation/cat-dog-classification.pptx) · [逐次按键对照稿 PDF](docs/presentation/speaker-notes.pdf) · [模型源码](ablation.py) · [训练权重](results/ablation/checkpoints/) · [实验汇总](results/ablation/summary.csv)

PPT 共 17 页，其中 9 页用于主讲，另有 8 页隐藏备查。演讲稿在每页的演讲者备注中。下载后用 PowerPoint 放映可以按次播放第 3、4、7 页的动画。PDF 可用于逐步对照画面和讲稿。

## 用已训练的 CNN 试一张图

在 Mac 终端执行以下命令。已经下载仓库时，进入项目根目录，从创建虚拟环境开始即可。

```bash
git clone https://github.com/TanTaiwoo07/cat-dog-classification.git
cd cat-dog-classification
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python predict_cnn.py
```

[predict_cnn.py](predict_cnn.py) 默认用普通八层模型 `improved_42.pt` 识别 [cat.png](cat.png)。把图片路径放在命令末尾就能换图。以下两次预测固定照片和种子，只更换网络结构，可以对照第 8 页的萨摩耶案例。

```bash
./.venv/bin/python predict_cnn.py data/oxford/images/samoyed_84.jpg --variant improved --seed 44
./.venv/bin/python predict_cnn.py data/oxford/images/samoyed_84.jpg --variant residual_se --seed 44
```

## 复核答辩中的数字

```bash
./.venv/bin/python verify_ablation.py
```

[复核脚本](verify_ablation.py) 使用 CPU 和仓库里的样例、权重、训练记录，不会修改权重。仓库附上了种子 42 对应的第一批 32 张训练照片和 3 张萨摩耶照片。这里做的是局部计算和已有记录的核对，完整训练需另行准备数据。

| 页码 | 核对内容 | 对应实现或记录 |
|---|---|---|
| 3 | 用原始猫照跟踪第 2 号通道的卷积值、SE 权重、乘积及残差相加 | `trace_gate()` 与 [组合版权重](results/ablation/checkpoints/residual_se_42.pt) |
| 4 | 对同一通道的偏置分别加减 0.0001，比较中央差分和自动求导 | `trace_gate()` |
| 5 | 对齐第一批训练图的编号，比较重设种子前后的增强结果 | `check_first_batch()` 与 [图片清单](data/manifest.csv) |
| 2、6、7、9 | 复核验证集选轮、配对差值、两种模块的交互及逐个排除种子的结果 | `compare_runs()` 与 [25 次训练记录](results/ablation/runs.csv) |
| 8 | 按相同种子和图片 ID 配对，分别统计猫狗改对、改错的次数 | `pair_photos()` 与 [5,000 条预测](results/ablation/predictions.csv) |

使用 Python 3.12 复核。本次环境为 PyTorch 2.15.0、Torchvision 0.29.2、NumPy 2.5.5 和 Pillow 13.0.0。依赖清单允许安装兼容版本。不同版本的随机序列和浮点计算可能有差异。

## 选择权重

`--variant` 选择结构，`--seed` 可选 42、43、44、45、46。每次训练 40 轮，按验证集挑选一份权重。表中取 5 次测试准确率的均值，单张图的预测得分不能代表模型整体准确率。

| `--variant` | 结构 | 平均测试准确率 |
|---|---|---:|
| `small` | 三层 CNN | 59.9% |
| `improved` | 普通八层 CNN | 84.7% |
| `residual` | 八层加残差连接 | 81.5% |
| `se` | 八层加压缩与激励模块（SE 通道注意力） | 80.9% |
| `residual_se` | 八层加残差连接和 SE | 82.8% |

[消融实验目录](results/ablation/checkpoints/) 包含上述 25 份权重。早期的单次训练还保留了 4 份权重，分别在 [原版目录](results/) 和 [改进版目录](results/improved/) 下的 `cnn_200_per_class.pt` 与 `cnn_600_per_class.pt`。这些文件名中的数字表示每个类别的训练图片数。PPT、对照稿和 29 份权重的文件校验值保存在 [SHA256SUMS](SHA256SUMS)，可在根目录执行 `shasum -a 256 -c SHA256SUMS` 检查。

## 恢复完整数据和评估模型

要重新评估 25 份权重，先下载完整数据，再运行消融实验。仓库保留了完整的划分清单，省略了原始数据压缩包、其余照片和分割掩膜。

```bash
./.venv/bin/python pet_data.py
./.venv/bin/python ablation.py
```

`ablation.py` 检查训练源码和数据清单的指纹，相符时自动复用已有权重并重新评估。要从零训练，请在另一个副本里先移走 `results/ablation/`，再运行 `ablation.py`。重复训练或评估会更新对应的结果文件。

## 早期实验与离线演示

用预训练 ResNet18 识别单张照片，再用同图对照测试遮挡、模糊、噪声、背景变化和黑白。项目也测试侧脸与卡通样本，比较拒绝预测的覆盖率与错误率，并用两种训练数据量从零训练一个小 CNN。

### 打开演示

下载仓库后在 Finder 中双击 [results/demo.html](results/demo.html)。选择图片、条件和强度即可看原图与扰动图，拖动阈值可查看当前图片是否需要人工复核，以及测试集上的覆盖率和接受后错误率。页面内嵌了预览图和实测结果，可以离线打开。

### 复现早期实验

在项目根目录使用上面的虚拟环境。准备过完整数据可跳过 `pet_data.py`。下面的训练命令会更新早期实验结果。

```bash
./.venv/bin/python predict.py
./.venv/bin/python pet_data.py
./.venv/bin/python experiment.py
./.venv/bin/python train_cnn.py
./.venv/bin/python train_cnn_optimized.py
./.venv/bin/python demo.py
open results/demo.html
```

- `predict.py` 默认预测项目中的 `cat.png`。要换图，把路径放在命令末尾，例如 `./.venv/bin/python predict.py "/你的照片路径/dog.jpg"`。首次运行若本地没有权重，Torchvision 会下载权重。
- `pet_data.py` 首次会从官方来源下载 Oxford 图片、标注和四个卡通图标。准备好 `data/manifest.csv` 后，评估和训练可分别运行。素材需要约 800 MB 下载空间，解压也会占用磁盘空间。
- `experiment.py` 用同一个预训练模型评估原图、困难样本和受控扰动。`train_cnn.py` 分别训练两组小 CNN，并在同一批 200 张原图上测试。
- `demo.py` 从已生成的 CSV 和模型输入预览图制作页面。如果重新跑了评估或训练，再运行一次即可更新演示。

### 实验记录

| 文件 | 用途 |
|---|---|
| `data/manifest.csv` | 查原图 ID、真实标签、数据划分、路径和来源 |
| `results/predictions.csv` | 看每张图、每种条件的模型预测、置信度和对错 |
| `results/metrics.csv` | 按分组比较样本数、准确率、平均最高组分数及相对原图变化 |
| `results/risk_coverage.csv` | 查看每个阈值的接受数、错判数、覆盖率和接受后错误率 |
| `results/training_history.csv` | 比较两组 CNN 每轮的训练损失和验证准确率 |
| `results/cnn_test_metrics.csv` | 查看两组 CNN 选中的轮次和对同一批测试原图的准确率 |
| `results/cnn_test_predictions.csv` | 查两组 CNN 对每张测试原图的最终预测 |
| [代码详解.md](代码详解.md) | 逐步核对关键函数、张量形状、计算方法和复现自测 |
| [7分钟答辩.md](7分钟答辩.md) | 早期 ResNet18 演示讲稿。最新答辩以页首的 PPT 备注和 PDF 为准 |

### 预训练 ResNet18 实测结果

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

## 残差连接与 SE 通道注意力的消融实验

在项目目录中执行以下命令。第一条需要完整的原始图片和数据清单，第二条将复核过的汇总写入离线演示。

```bash
./.venv/bin/python ablation.py
./.venv/bin/python demo.py
```

`ablation.py` 比较三层 CNN、八层 CNN、八层加残差、八层加 SE 和八层同时加两种模块。每种结构使用种子 42 到 46 各训练一次。每次固定 1,200 张训练图、120 张验证图和 200 张测试图。三层结构也按 40 轮、批大小 32、相同的数据增强和 AdamW 学习率计划重新训练。早期的 52.5% 和 84.5% 来自上面的单次对照。

- 在 `FeatureBlock.forward` 中，通道数较少的输入先补零，再与卷积分支相加。残差连接没有增加可训练参数。
- 在 `ChannelAttention.forward` 中，每个通道得到一个权重。以 32 通道为例，门控网络将每张图的 32 个空间平均值压缩到 4 个数，再映射回 32 个权重。形状为 [B, 32, 1, 1] 的权重可以乘到整张特征图上。
- 同时启用时，先给卷积结果加权，再加回输入。每个种子里的四个八层网络共享初始卷积和分类层参数值，训练时各自独立更新。三层与八层的比较同时涉及深度、通道数、批归一化和 Dropout。
- 每轮用验证集评分。同分时比较验证损失，分数和损失都相同则保留较早的一轮。所有模型选定后，统一在 CPU 上测试。五次重复的样本标准差反映训练随机性，测试照片始终是同一批。

训练中断后可重新运行。程序按脚本与清单的指纹复用完整的权重文件。要完全重跑或替换同名图片时，先将 `results/ablation` 整个目录另存，再运行上述命令。

| results/ablation 下的文件 | 内容 |
|---|---|
| `summary.csv` | 各结构的测试准确率均值、样本标准差与极值，准确率以 0 到 1 的小数表示 |
| `runs.csv` | 每次选中轮次、验证分数、猫狗分别答对多少张及权重路径 |
| `training_history.csv` | 25 次训练的 1,000 条逐轮记录 |
| `predictions.csv` | 5,000 条预测，按模型、种子和照片 ID 定位 |
| `checkpoints/` | 25 份权重。使用 `build_model(saved["variant"])` 创建相应模型，再加载 `saved["model_state_dict"]` |
