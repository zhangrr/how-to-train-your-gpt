# 第 1 章 —— 环境搭建与工具

## 开始之前你需要了解的事

### "Python 到底是什么？"

Python 就是一种**告诉计算机该做什么的语言**。你把指令写在 `.py` 文件里，Python 会"读取"并逐行执行。如果你写过任何 Python 代码——哪怕只是 `print("hello")`——你就已经准备好了。

### "GPU 是什么？为什么需要它？"

**类比：** 想象你需要给 10,000 块小瓷砖上色。

- **CPU** 就像一位大师画家，一次画一块瓷砖——精确但缓慢。
- **GPU** 就像 10,000 个美术学生，每人同时画一块瓷砖——更快，尽管每个学生都比大师"笨"。

训练神经网络涉及数百万次**相同且独立的数学运算**（矩阵乘法）。GPU 拥有数千个小核心，专为此设计。GPU 训练速度可以比 CPU 快 50-100 倍。

**一定需要 GPU 吗？** 不——我们的迷你测试模型可以在 CPU 上运行，只是很慢（分钟 vs 小时）。要做真正的训练，GPU 是必需的。

| 你的硬件 | 能训练什么 | 大致速度 |
|---|---|---|
| 仅 CPU | 迷你模型（4 层，256 维） | 数小时 |
| Apple M1/M2/M3 | 小型模型（12 层，768 维） | 数小时 |
| RTX 3060（12GB）/ RTX 4060（8GB） | GPT-2 small（1.51 亿参数，含 SwiGLU） | 几小时 |
| RTX 3090/4090（24GB） | GPT-2 medium（3.5 亿参数） | 几小时 |
| A100（80GB） | GPT-2 large（7.74 亿参数） | 数小时 |

### "虚拟环境是什么？"

虚拟环境（`venv`）就像一个**干净的、专属于这个项目的厨房**。没有它，你项目的食材（Python 包）会和电脑上其他所有东西混在一起——当两个项目需要同一个包的不同版本时就会冲突。

```bash
# 创建一个干净的厨房
python -m venv gpt_env

# 走进去
source gpt_env/bin/activate          # Mac/Linux
# 或者：
gpt_env\Scripts\activate             # Windows

# 现在 pip install 只影响这个厨房
# 要离开：输入 `deactivate`
```

### "pip 是什么？"

`pip` 是 Python 的**包安装器**。它从互联网上下载别人写好的代码（库）并安装到你的环境中。把它想象成 Python 代码的"应用商店"。

### "PyTorch 是什么？"

PyTorch 是我们用来构建神经网络的框架。它提供：

| PyTorch 功能 | 作用 | 类比 |
|---|---|---|
| `torch.Tensor` | 多维数组 | 像 NumPy 数组，但可以放在 GPU 上 |
| `torch.nn.Module` | 网络的构建模块 | 可以拼接在一起的乐高积木 |
| `torch.optim` | 更新权重的算法 | 机器学习中"学习"的部分 |
| `autograd` | 自动计算梯度 | 自动帮你做微积分 |
| `DataLoader` | 高效地喂数据 | 一条传送带，把训练数据送过来 |

## 安装——一步一步来

```bash
# 第 1 步：创建虚拟环境
python -m venv gpt_env

# 第 2 步：激活它
source gpt_env/bin/activate          # Mac/Linux
# gpt_env\Scripts\activate           # Windows

# 第 3 步：安装 PyTorch（选择适合你的版本）
# 仅 CPU（默认，到处都能用）：
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Apple Silicon（M1/M2/M3）：
# pip install torch torchvision torchaudio

# NVIDIA GPU（CUDA 11.8）：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# NVIDIA GPU（CUDA 12.1 - 较新的显卡如 RTX 40 系列）：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 第 4 步：安装其余包
pip install tiktoken datasets numpy matplotlib

# 第 5 步：验证一切正常
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 那笔者的实际情况是 Nvidid 3060 8G 显卡，那用uv来管理python，ubuntu 22.04.5 LTS

```bash
# 命令如下：

# 安装nvidia驱动
sudo apt install nvidia-driver-590

# 装uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 建项目目录
mkdir model
cd model

# 指定版本是python 3.12，这个稳定
uv venv --python 3.12
. .venv/bin/activate

# 第 3 步：安装 PyTorch（选择适合你的版本）
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 第 4 步：安装其余包
uv pip install tiktoken datasets numpy matplotlib

# 第 5 步：验证一切正常
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```



## 每个库的详细用途

| 库 | 功能 | 为什么需要它 |
|---|---|---|
| **torch** | PyTorch 核心：张量、GPU 运算、自动求导 | 基础——其他一切都建立在它之上 |
| **tiktoken** | OpenAI 的快速 BPE 分词器 | 和 GPT-3.5/4 用的是同一个分词器。用 Rust 编写，极快 |
| **datasets**（HuggingFace） | 下载 + 缓存训练数据 | 省去手动下载和解析维基百科的麻烦 |
| **numpy** | CPU 上的快速数值数组 | 用于快速数据操作（虽然大部分工作由 PyTorch 处理） |
| **matplotlib** | 创建图表和图形 | 可视化训练损失——模型在学习吗？ |
| **math**（内置） | sqrt、sin、cos、pi | 位置编码需要的数学常量 |
| **time**（内置） | 测量经过的时间 | 跟踪训练速度（词元/秒） |
| **os**（内置） | 创建目录、保存文件 | 保存模型检查点，以免丢失进度 |

## 完整的导入代码块 01.py

```python
# ===== 功能：Python 标准库 =====
import math              # 原因：sqrt()、sin()、cos() 用于位置编码的数学运算
import time              # 原因：测量训练速度（每秒处理多少词元）
import os                # 原因：创建目录、保存/加载模型检查点文件
from dataclasses import dataclass  # 原因：干净的配置类——不用乱糟糟的字典

# ===== 功能：NumPy —— CPU 数组库 =====
import numpy as np       # 原因：CPU 数组上的快速数值运算
                         #      （主要用于快速数据检查，不做苦活、重活）

# ===== 功能：PyTorch —— 神经网络框架 =====
import torch             # 原因：核心库——张量、GPU 支持、自动求导
import torch.nn as nn               # 原因：神经网络构建模块：
                                     #      Linear（全连接层）、Embedding（查找表）、
                                     #      Dropout（正则化）、ModuleList（堆叠层）
import torch.nn.functional as F     # 原因：在 forward() 中使用的无状态函数：
                                     #      softmax（转换为概率）、
                                     #      cross_entropy（衡量预测误差）、
                                     #      silu（SwiGLU 激活函数）
from torch.utils.data import Dataset, DataLoader  # 原因：高效的数据管道
#                                  Dataset = 定义如何加载一个样本
#                                  DataLoader = 批处理、打乱、预取

# ===== 功能：tiktoken —— OpenAI 的快速 BPE 分词器 =====
import tiktoken          # 原因：和 GPT-3.5/GPT-4 相同的字节对编码分词器
                         #      用 Rust 编写，比纯 Python 分词器快约 100 倍
                         #      高效处理 50K+ 词汇表

# ===== 功能：HuggingFace datasets —— 下载训练文本 =====
from datasets import load_dataset    # 原因：一行代码下载 WikiText-103
                                     #      自动处理缓存（只下载一次）、
                                     #      流式传输（数据集太大放不下磁盘时）、
                                     #      以及格式转换

# ===== 功能：matplotlib —— 绘制损失曲线 =====
import matplotlib.pyplot as plt      # 原因：可视化训练进度
                                     #      损失在下降吗？是否停滞了？
                                     #      一张图胜过 1,000 行日志

# ===== 功能：快速验证 =====
# 原因：在写 500 行代码之前，先测试你的环境。
#      现在发现一个缺失的导入，能省下后面几小时的调试。
print("所有导入就绪！")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:             {torch.cuda.get_device_name(0)}")
    print(f"GPU 显存:      {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

**预期输出（有 GPU）：**
```bash
所有导入就绪！
PyTorch 版本: 2.5.1+cu121
CUDA 可用:  True
GPU:             NVIDIA GeForce RTX 3060
GPU 显存:      12.5 GB
```

> 注意：PyTorch 版本号和 GPU 型号会因你的环境而异。只要 `CUDA 可用: True` 就说明 GPU 配置正确。

**预期输出（仅 CPU）：**
```
所有导入就绪！
PyTorch 版本: 2.5.1
CUDA 可用:  False
```

如果你看到 GPU 输出，说明你已经准备好训练了。如果只看到 CPU，训练也能跑——只是慢一些。无论哪种情况，让我们继续。

---

## 常见安装问题排查

| 问题 | 可能原因 | 解决方案 |
|---|---|---|
| `torch.cuda.is_available()` 返回 `False` | CUDA 版本与 PyTorch 不匹配 | 用 `nvidia-smi` 查看驱动支持的 CUDA 版本，然后安装对应的 PyTorch |
| `ModuleNotFoundError: No module named 'torch'` | 没有激活虚拟环境 | 运行 `source .venv/bin/activate`（或 Windows 上 `.venv\Scripts\activate`） |
| `CUDA error: no kernel image is available` | GPU 太旧，不支持当前 CUDA 版本 | 降级到支持你 GPU 的 CUDA 版本（如 cu118） |
| 安装 PyTorch 时下载很慢 | 网络问题 | 使用国内镜像源，或设置代理 |

> 💡 **快速诊断命令：**
> ```bash
> nvidia-smi                    # 查看 GPU 型号和驱动版本
> python -c "import torch; print(torch.version.cuda)"  # PyTorch 编译时的 CUDA 版本
> ```
> 确保 `nvidia-smi` 显示的 CUDA 版本 ≥ PyTorch 需要的版本即可。

---

## 如何理解本教程的其余部分

每一章都遵循这个模式：

1. **类比** —— 用大白话解释概念（像教 5 岁小孩一样）
2. **数学** —— 展示实际公式以及为什么有效
3. **代码** —— 每一行都标注了它做什么（WHAT）以及为什么（WHY）
4. **可视化** —— 图表或实例展示数据如何流动

如果你感到迷失，回到类比部分。如果代码让你头大，专注于 WHAT/WHY 注释——它们被设计成可以从上到下像故事一样阅读。

---

**上一章：** [第 0 章 —— 概览](00_overview_zh.md)
**下一章：** [第 2 章 —— 分词](02_tokenization_zh.md)
