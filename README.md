# 猫狗图像分类 · 残差连接与 SE 通道注意力

[答辩 PPT](docs/presentation/cat-dog-classification.pptx) · [逐次按键讲稿](docs/presentation/speaker-notes.pdf) · [模型权重](results/ablation/checkpoints/) · [实验结果](#实验结果) · [网络结构](#网络结构) · [运行环境与算力](#运行环境与算力) · [三平台复现](#复现步骤)

给卷积神经网络（CNN）加上残差连接和压缩与激励模块（SE），识别猫狗会更准吗？我们用 PyTorch 从零训练了一个三层基线和四种八层模型，每种训练 5 次。**普通八层 CNN 的平均测试准确率最高，为 84.7%**。同时加入两种模块的组合版为 82.8%。

![同用种子 44，普通八层和组合版都认对了猫。对右边的萨摩耶，普通八层预测为狗，得分 99.79%，组合版预测为猫，得分 54.47%。](docs/figures/predictions.png)

种子 44 下，两版模型都认对了[第 2 页的猫照](cat.png)，却对[第 8 页的萨摩耶](data/oxford/images/samoyed_84.jpg)给出了不同判断。图中百分比是单张照片的预测概率。左图用于演示，右图来自测试集。

## 实验结果

我们将 [Oxford-IIIT Pet 照片](data/manifest.csv)分成互不重叠的三组，1,200 张用于训练，120 张用于验证，200 张用于测试。每组猫狗各半。每种结构使用种子 42 至 46 各训练一次，先用验证集选出权重，再在同一批测试图上评分。

| 模型 | 平均准确率 | 标准差¹ | 最低至最高 | 可训练参数 | `--variant` |
|---|---:|---:|---:|---:|---|
| 三层 CNN | 59.9% | 3.5 | 54.5%–63.5% | 23,714 | `small` |
| **普通八层** | **84.7%** | 2.9 | 80.0%–88.0% | 841,570 | `improved` |
| 八层 + 残差 | 81.5% | 3.5 | 77.5%–86.5% | 841,570 | `residual` |
| 八层 + SE | 80.9% | 2.1 | 79.5%–84.5% | 856,630 | `se` |
| 八层 + 残差 + SE | 82.8% | 6.1 | 72.5%–88.0% | 856,630 | `residual_se` |

¹ 表中采用样本标准差，单位为百分点，反映 5 个随机种子下准确率的波动。

[结果汇总](results/ablation/summary.csv) · [25 次训练明细](results/ablation/runs.csv) · [1,000 条逐轮记录](results/ablation/training_history.csv)

### 为什么要按种子配对

普通八层和组合版的最高分都是 88.0%，出现在不同种子下。把同一种子的两次训练连起来看，组合版在 5 对中只领先 1 次。即使去掉差距最大的种子 44，其余 4 对中，组合版仍平均低 0.5 个百分点。

![普通八层与组合版按种子配对。种子 42 到 46 的组合版减普通版依次为 −1.5、+3.0、−7.5、−1.5、−2.0 个百分点。](docs/figures/paired-accuracy.png)

### SE 的效果取决于是否接入残差

在四种八层模型中，每次只切换 SE，就能分别测出它在两种条件下的作用。

- **没有残差连接时**，加上 SE 后，平均准确率从 84.7% 降到 80.9%，下降 3.8 个百分点。
- **有残差连接时**，加上 SE 后，平均准确率从 81.5% 升到 82.8%，提高 1.3 个百分点。

这两次变化的差值是 **1.3 − (−3.8) = 5.1 个百分点**，即这次实验测得的交互效应。

### 哪些照片改变了结果

从普通八层换到组合版后，按种子和图片编号对齐[逐图预测](results/ablation/predictions.csv)。组合版在猫照上改对 33 次、改错 22 次，在狗照上改对 34 次、改错 64 次。两类合计少答对 19 次，除以 1,000 对预测，正好解释了 **1.9 个百分点**的差距。

这 1,000 对预测只涉及 200 张不同照片。我们已经依据这批结果比较过模型，如果要估计最终模型在新照片上的表现，还需要一批独立测试图。

## 网络结构

[预处理](train_cnn.py#L23-L29)将 RGB 照片等比缩放、中心裁剪到 96 × 96。[八层 CNN](train_cnn_optimized.py#L23-L54) 把像素值映射到 [−1, 1]，再送入四组卷积。每组包含两层 3 × 3 卷积，组末用最大池化将高宽减半。最后对 192 张特征图分别取平均值，经过 Dropout（训练时丢弃率 0.25）和全连接层，输出猫、狗两个分数。

![八层卷积网络。四组池化后的形状依次为 32×48×48、64×24×24、128×12×12、192×6×6。第一组先用 SE 给特征图加权，再与补齐通道的输入相加。](docs/figures/architecture.png)

图中尺寸按通道数、高、宽排列，BN 表示批归一化。四种八层模型共用同一套卷积结构，差别在每组第二次批归一化之后。

- [压缩与激励模块（SE）](ablation.py#L26-L39) 先对每个通道取空间平均值，再让所有均值一起经过两层全连接和中间的 ReLU。第一组的维度为 `32 → 4 → 32`。Sigmoid 给出 32 个权重，同一通道的所有位置共享一个权重。
- [残差连接](ablation.py#L42-L58) 让输入绕过卷积分支。第一组把 3 个通道补到 32 个，和加权后的特征逐元素相加，再做 ReLU 和池化。补零不引入可训练参数。

### 从代码检查实验设计

| 第 3 页 · 跟踪一个特征值 | 第 5 页 · 检查训练输入 |
|:---:|:---:|
| [![第 3 页，SE 乘法与残差加法的代码和实测数值](docs/figures/slide-03.png)](docs/figures/slide-03.png) | [![第 5 页，重设随机种子前后，第一批 32 张训练图的逐像素对比](docs/figures/slide-05.png)](docs/figures/slide-05.png) |

[第 3、4 页的数值复核](verify_ablation.py#L35-L83) 使用 `residual_se_42.pt`。在第一组第 2 号通道的 (48, 48) 位置，批归一化后的特征值 2.3371 乘以权重 0.6275，得到约 1.4665。捷径带回归一化后的蓝色分量 −0.5373，相加后约为 0.9292。对同一通道的门控偏置分别加减 0.0001，中央差分和自动求导都得到约 −0.00314908。

[第 5 页的对照](verify_ablation.py#L85-L113) 固定了照片顺序，但 SE 初始化会额外消耗随机数。建模后重设种子，普通八层和组合版首批增强图逐像素一致的数量才从 0/32 变成 32/32。

[训练代码](ablation.py#L81-L110) 使用 AdamW、OneCycleLR、峰值学习率 0.003、权重衰减 0.01 和批大小 32。训练时随机水平翻转、平移，验证和测试使用固定预处理。每次训练 40 轮，优先选验证准确率最高的一轮，同分时选验证损失更低的一轮，两项都相同时保留较早的一轮。

## 运行环境与算力

[设备选择代码](compute_device.py)在程序启动时检查 PyTorch 可用的计算后端。训练、验证、测试、自训 CNN 和预训练 ResNet18 预测共用同一套规则。运行时会显示实际选中的设备。

| 运行平台 | 优先使用 | 加速不可用时 |
|---|---|---|
| Windows、Linux | NVIDIA GPU，要求 `torch.cuda.is_available()` 为真 | CPU |
| macOS | Apple GPU，要求 `torch.backends.mps.is_available()` 为真 | CPU |

图片解码和随机增强在 CPU 上完成，每批输入、标签和模型参数在同一设备上计算。选中的权重保存为 CPU 张量，便于跨设备加载。ResNet18 的类别概率归并和 [答辩数值复核](verify_ablation.py)保留在 CPU 上，以便使用双精度计算。

### 实测环境与训练预算

下表记录[原始实验版本](https://github.com/TanTaiwoo07/cat-dog-classification/tree/5e92a2bc241862193e52054c770f44e103396d5b)在同一台 Mac 上的测速结果。CUDA 尚无实机耗时数据。

| 本次实测环境 | 配置 |
|---|---|
| 设备 | Apple M5 Pro，18 核 CPU、20 核 GPU、48 GB 统一内存 |
| 系统 | macOS 27.3.1 · arm64 · Python 3.12.16 |
| 依赖 | PyTorch 2.15.0 · torchvision 0.29.2 · NumPy 2.5.5 · Pillow 13.0.0 |
| 原始测速分工 | 训练和验证用 MPS，单图预测、数值复核和最终测试用 CPU |

| 任务 | 本机耗时 | 计时范围 |
|---|---:|---|
| 普通八层预测一张猫照 | 1.09 秒 | CPU 实测，含程序启动与加载权重 |
| 核对答辩第 2 至 9 页 | 1.25 秒 | CPU 实测，包含前向计算、梯度与记录核对 |
| 用已有的 25 份权重重新评估 | 14.1 秒 | 实测，数据已就绪，重新生成 5,000 条预测 |
| 从零训练普通八层一次 | 38.2 秒 | MPS 实测，种子 42，含 40 轮训练和验证 |
| 五种结构各训练一次 | 180.6 秒 | MPS 实测，种子 42，共 200 轮 |
| **完整重训 25 次，MPS** | **约 15 分钟** | 估算，按 5 个模型的实测总时间乘以 5 |
| **完整重训 25 次，CPU** | **约 2.6 小时** | 估算，按本机 4 线程各模型前 2 轮的均值外推 |

两项估算均不含下载和最终测试。完整实验共 1,000 轮，每轮 38 个批次，合计 **38,000 次参数更新**。这台 Mac 的训练进程峰值内存占用约 1.8 GiB。按本次数据量和批大小，建议为 Mac 或 CPU 版准备 **8 GB 或更多系统内存、5 GB 可用磁盘**。安装 CUDA 版还需为 GPU 运行库和下载缓存预留额外空间。以上为建议值，未实测最低内存或显存要求。

<details>
<summary>查看计算量、内存与耗时的估算方法</summary>

- [逐模型测速记录](docs/benchmark.csv)列出了每种模型的参数量、乘加次数、MPS 用时、内存采样值和 CPU 两轮用时。测速沿用原始训练数据、批大小及优化器，单独运行，不改变表中的准确率。
- **计算量**按卷积层和全连接层统计。输入一张 96 × 96 RGB 照片，三层约需 2,522 万次乘加，普通八层约需 4.27 亿次。这里仅计一次前向计算，省略归一化、激活、池化、逐元素运算和反向传播。
- **MPS** 在每次训练计时前后同步设备。5 个模型各跑 40 轮共 180.55 秒，重复 5 个种子约需 903 秒。macOS 记录的峰值内存占用为 1.80 GiB。每 50 毫秒采样一次，Metal 驱动分配量最高约 1.10 GiB，包含缓存，不能与统一内存占用直接相加。
- **CPU** 在同一台 Mac 上将 PyTorch 计算线程数设为 4，每种结构实测前 2 轮训练和验证。将各结构的平均单轮时间相加，再乘 40 轮和 5 个种子，约为 2.57 小时。其他处理器的用时会不同。单图预测和答辩复核分别启动 3 次，表中取中位数。
- **存储**方面，项目文件约 110 MiB，完整数据下载约 774 MiB，解压后另占约 848 MiB。本机 Python 虚拟环境约 811 MiB。建议空间还考虑了 Git 历史、安装缓存及新生成的权重。

</details>

## 复现步骤

先安装 Git 和 64 位 Python 3.12。已经下载项目的读者可以直接进入项目根目录，按操作系统选择下面的命令。

```bash
git clone https://github.com/TanTaiwoo07/cat-dog-classification.git
cd cat-dog-classification
```

[Windows](#windows) · [Linux](#linux) · [macOS](#macos) · [检查设备](#检查设备与预测) · [重新评估](#恢复数据并重新评估) · [从零训练](#从零训练并保留原结果)

下面直接调用[虚拟环境中的 Python](https://docs.python.org/3.12/library/venv.html)，无需激活环境。装好依赖后，单图预测和答辩复核可以离线运行。

**Windows 和 Linux 先选择安装包。** 下面以 PyTorch 2.14.1 和 torchvision 0.29.1 为例。项目会自动选设备，安装包需要与硬件和驱动匹配。

- **有 NVIDIA 显卡**时，先在终端运行 `nvidia-smi` 确认驱动可以识别显卡。示例使用 CUDA 13.0 构建 `cu130`。若显卡或驱动需要其他版本，请根据 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)和[版本配对表](https://pytorch.org/get-started/previous-versions/)选择合适的构建。
- **只使用 CPU** 时，将安装命令末尾的 `/cu130` 换成 `/cpu`。其他命令相同。
- **之前已装 CPU 版，想切换到 CUDA** 时，在安装 `torch` 和 `torchvision` 的那条命令中将 `pip install` 换成 `pip install --force-reinstall`，使用相应 CUDA 安装源。只更新 `requirements.txt` 中的依赖不一定会替换已安装的 CPU 版。

### Windows

以下命令适用于 64 位 Windows 的 **PowerShell**。若系统没有 `py` 启动器，可先用 `python --version` 确认是 3.12，再把第一行的 `py -3.12` 替换成 `python`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 `
    --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe compute_device.py
.\.venv\Scripts\python.exe predict_cnn.py
.\.venv\Scripts\python.exe verify_ablation.py
```

### Linux

以下 **Bash** 命令适用于使用 glibc 2.28 或更高版本的 x86-64 Linux 发行版。若创建虚拟环境时提示缺少 `venv`，请安装与 Python 3.12 对应的虚拟环境组件。

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python compute_device.py
./.venv/bin/python predict_cnn.py
./.venv/bin/python verify_ablation.py
```

### macOS

以下命令对应本次实测的 Apple 芯片环境。这里固定了四个依赖的版本。

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 \
    numpy==2.5.5 Pillow==13.0.0
./.venv/bin/python compute_device.py
./.venv/bin/python predict_cnn.py
./.venv/bin/python verify_ablation.py
```

### 检查设备与预测

[compute_device.py](compute_device.py) 会显示 PyTorch 版本、当前设备，并在该设备执行一次矩阵乘法。使用 CUDA 时还会打印显卡型号。显卡可用时，后续预测和训练会自动沿用相同的选择规则。

| 检查结果 | 含义和处理方法 |
|---|---|
| `计算设备 CUDA` 且矩阵乘法通过 | PyTorch 已经能在 NVIDIA GPU 上执行计算 |
| `计算设备 MPS` 且矩阵乘法通过 | PyTorch 已经能在 Apple GPU 上执行计算 |
| `计算设备 CPU` | 可以直接运行。如果预期使用 NVIDIA 显卡，检查下面两项 |
| `PyTorch 的 CUDA 版本 未包含 CUDA` | 确认用了项目虚拟环境，并从适合本机的 CUDA 安装源重新安装 |
| 已显示 CUDA 版本，但 `CUDA 可用 False` | 检查驱动、`nvidia-smi` 和当前进程能够访问的 GPU |

[设备测试](tests/test_devices.py)包括平台选择、训练、权重转存和预测。Windows 运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`，Linux 和 macOS 运行 `./.venv/bin/python -m unittest discover -s tests -v`。测试会在 CPU 和本机实际可用的加速设备上各跑一次小批量训练。

> 本次已在 Mac 上实测 MPS 和 CPU。Windows x64 和 Linux x86-64 的 CPU、CUDA 13.0 安装包均已通过依赖解析，设备选择采用模拟测试，尚未在 NVIDIA GPU 上实跑。

[predict_cnn.py](predict_cnn.py) 默认加载 `improved_42.pt`，对 `cat.png` 预测为猫，概率约 **93.20%**。页首对比图用的是种子 **44**。要换照片或权重，在脚本名后追加 `data/oxford/images/samoyed_84.jpg --variant residual_se --seed 44`，即可重现第 8 页的误判。

[verify_ablation.py](verify_ablation.py) 读取仓库附带的样例、权重和 CSV。正常完成时，重设种子后首批图片应有 **32/32** 张增强结果相同，组合版平均差为 **−1.9** 个百分点。依赖版本、硬件和计算后端可能影响随机序列与浮点结果。若缺少首批照片，先按下节恢复完整数据。

### 恢复数据并重新评估

仓库附带 32 张首批训练图片和 3 张萨摩耶样例。[pet_data.py](pet_data.py) 下载完整数据和标注，恢复图片清单。[ablation.py](ablation.py#L183-L214) 默认只评估 25 份已训练权重，不会触发训练。它把本机的结果写入 `results/evaluation/`，保留[原始实验记录](results/ablation/)。不同设备的置信度末位可能略有差异。

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe pet_data.py
.\.venv\Scripts\python.exe ablation.py
```

**Linux 和 macOS**

```bash
./.venv/bin/python pet_data.py
./.venv/bin/python ablation.py
```

### 从零训练并保留原结果

准备好完整数据后使用 `--retrain`，无需先评估归档权重。程序在 `results/retrain/` 里从随机权重开始训练，按验证集选轮，然后在同一批测试图上评估。

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe ablation.py --retrain
```

**Linux 和 macOS**

```bash
./.venv/bin/python ablation.py --retrain
```

中断后重复运行同一命令，程序会复用训练源码、数据清单、设备类型和模型配置相符的完整权重。未完成的那一组从头训练。切换设备类型或修改训练代码前，可另存 `results/retrain/` 保留上次训练记录。

完成后查看 `results/retrain/summary.csv`，按 `variant` 和 `seed` 对照 `runs.csv`。单图预测和答辩复核脚本仍默认读取归档权重。

## 答辩与项目资料

| 资料 | 用途 |
|---|---|
| [PowerPoint](docs/presentation/cat-dog-classification.pptx) · [逐次按键讲稿 PDF](docs/presentation/speaker-notes.pdf) | 9 页主讲、8 页隐藏备查。演讲稿在备注中，第 3、4、7 页有逐步动画 |
| [25 份消融实验权重](results/ablation/checkpoints/) · [校验清单](SHA256SUMS) | 清单覆盖 PPT、PDF 和全部 29 份自训练权重，包括早期单次训练的 4 份 |
| [早期实验与结果](docs/early-experiments.md) · [代码详解](代码详解.md) · [离线演示](results/demo.html) | 预训练 ResNet18、图像扰动、拒绝预测与早期 CNN 训练对照。下载仓库后用浏览器打开 HTML |

残差连接和通道注意力的原理分别见 [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) 和 [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)。本项目在自建的八层 CNN 上实现这两种机制。

照片、物种标签和分割掩膜来自 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)。早期实验的 4 张卡通图来自 [Twemoji v14.0.2](https://github.com/twitter/twemoji/tree/v14.0.2)，出处和处理方式见[素材说明](docs/early-experiments.md#素材来源)。
