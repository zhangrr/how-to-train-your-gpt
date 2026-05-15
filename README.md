# 🧠 如何训练你的 GPT

> *一份从零开始构建世界级语言模型的指南。讲解方式像给五岁小孩说故事，构建标准像给工程师写规范。*
>
> *我做这个项目的初衷是学习自己没完全搞懂的东西——尤其是注意力机制（Attention）那部分。我大量使用 AI 来理解核心概念并验证它们。*

<p align="center">
  <img src="https://img.shields.io/badge/chapters-12-blue" alt="12 章">
  <img src="https://img.shields.io/badge/lines-3%2C900%2B-green" alt="3,900+ 行">
  <img src="https://img.shields.io/badge/prerequisite-python%20basics-orange" alt="仅需 Python 基础">
  <img src="https://img.shields.io/badge/architecture-LLaMA%203%20style-purple" alt="LLaMA 3 风格架构">
  <img src="https://img.shields.io/badge/purpose-learning%20only-lightgrey" alt="仅供学习">
</p>


---

## 📖 前言

本篇翻译自 https://github.com/raiyanyahya/how-to-train-your-gpt 

但有个问题，就是其中有些类比方式需要修改，更适合工程师，另外还有一些重要的细节也需要补充资料。

所以补充一些东西，也尽量保留原版的味道。

## 📖 这是什么？

这是一本 **12 章、3,900+ 行的交互式教科书**，手把手教你从零开始构建、训练和运行一个现代语言模型——和 ChatGPT、Claude、LLaMA、Mistral 背后的架构属于同一家族。

你不只是"读"关于 Transformer 的内容，而是 **亲手写下每一行代码**：分词器（Tokenizer）、嵌入（Embedding）、注意力、训练循环、推理引擎。每一行都有注释，解释它 **做了什么** 以及 **为什么这么做**。

---

## 🤔 为什么要做这个

大多数 ML 教程都逃不出两个坑：

| ❌ 太浅 | ❌ 太学术 | ✅ 本指南 |
|---|---|---|
| `model = GPT().fit(data)` | 40 页论文，密密麻麻的数学符号 | 五岁小孩的类比 → 完整可运行代码 |
| 你只学会了调 API | 默认你有 ML 博士学位 | 零 ML 经验也能上手 |
| 完全不了解内部原理 | 没有实际示例 | 每一行都标注了"做什么"和"为什么" |

**目标：** 学完之后，你不只是知道注意力"有用"。你会理解 `1/√d_k` 背后的方差论证、RoPE 如何通过旋转捕获相对位置、为什么 pre-norm 在深层网络中优于 post-norm，以及反向传播时每个梯度的流向。

---

## 👥 适合谁？

| 🧑‍💻 你是…… | 📚 你需要…… |
|---|---|
| 一个好奇 ChatGPT 到底怎么工作的 Python 开发者 | 基础 Python（函数、类、列表）。不需要 ML 经验 |
| 一个想深入理解 Transformer 的学生 | 愿意阅读约 3,500 行带注释代码的耐心 |
| 一个在评估 LLM 架构的工程师 | 理解各种技术权衡（RoPE vs 学习式位置编码、RMSNorm vs LayerNorm） |
| 一个在其他教程里被"注意力"搞晕的人 | 派对类比 + 用真实数字走一遍的完整示例 |

**🔧 前置要求：** Python 基础（变量、函数、类、`pip install`）。就这些。不需要微积分、线性代数或 PyTorch 经验——我们边做边教。

---

## 🗺️ 章节目录

| 章节 | 你将学到什么 |
|---|---|
| **[0: 概览](chapters/00_overview_zh.md)** | 什么是 GPT？全局视角 |
| **[1: 环境搭建](chapters/01_setup_zh.md)** | 安装工具、GPU vs CPU、虚拟环境、PyTorch 基础 |
| **[2: 分词](chapters/02_tokenization_zh.md)** | BPE 详解：「unbelievably」如何变成 token |
| **[3: 嵌入](chapters/03_embeddings_zh.md)** | 数字如何变成语义。king − man + woman = queen |
| **[4: 位置编码](chapters/04_positional_encoding_zh.md)** | RoPE：为什么 LLaMA 旋转向量而不是加数字 |
| **[5: 注意力](chapters/05_attention_zh.md)** | ⭐ 核心中的核心。Q、K、V，缩放，因果掩码，8 步详解 |
| **[6: Transformer 块](chapters/06_transformer_block_zh.md)** | RMSNorm、SwiGLU、残差连接、pre-norm vs post-norm |
| **[7: 完整 GPT 模型](chapters/07_gpt_model_zh.md)** | 1.51 亿参数模型（含 SwiGLU）、权重绑定、logits 解释 |
| **[8: 训练流水线](chapters/08_training_zh.md)** | 交叉熵、反向传播、AdamW、余弦预热、混合精度 |
| **[9: 推理](chapters/09_inference_zh.md)** | KV 缓存、温度、top-k/p、束搜索、重复惩罚 |
| **[10: 完整脚本](chapters/10_full_script_zh.md)** | 可运行的 `main_zh.py`：所有代码合为一个文件 |
| **[11: 术语表](chapters/11_glossary_zh.md)** | 架构溯源表、参数分解 |

> ⭐ **从 [第 0 章](chapters/00_overview_zh.md) 开始，按顺序阅读。** 每一章都建立在前一章的基础上。

---

## 🏗️ 你将构建什么

| 🧩 组件 | 📝 代码行数 | 💡 你将理解什么 |
|---|---|---|
| **BPE 分词器** | ~60 | GPT-4 如何把 "unbelievably" 拆成 "un" + "believ" + "ably" |
| **嵌入层** | ~30 | "cat" 和 "dog" 为什么在 768 维空间中彼此靠近 |
| **RoPE** | ~70 | 为什么 LLaMA 旋转向量而不是加位置数字 |
| **多头注意力** | ~120 | 每个现代 LLM 背后精确的 8 步计算过程 |
| **Transformer 块** | ~50 | 为什么残差连接是"梯度高速公路" |
| **完整 GPT 模型** | ~200 | 1.51 亿参数模型，含 SwiGLU、权重绑定和 pre-norm |
| **训练流水线** | ~250 | AdamW、余弦预热、混合精度、梯度累积 |
| **推理引擎** | ~80 | KV 缓存、温度、top-k/p、束搜索（Beam Search） |

> 💎 **约 860 行核心模型代码，约 2,600 行解释和图示**

---

## 🏛️ 架构

本指南实现的是 **最新公开文档记录的** 纯解码器 Transformer：

| 🧬 技术 | 📦 来源模型 | ⚡ 为什么重要 |
|---|---|---|
| **RoPE** | LLaMA, Mistral, Qwen | 无需学习参数即可表达相对位置 |
| **RMSNorm** | LLaMA, Mistral, Gemma | 比 LayerNorm 快 15%，效果相当 |
| **SwiGLU** | PaLM, LLaMA, Gemini | 学习哪些信息该放行、哪些该拦截 |
| **Pre-Norm** | GPT-3, 所有现代模型 | 100+ 层也能稳定训练 |
| **AdamW** | GPT-3+ | 比原版 Adam 泛化更好 |
| **BPE** | GPT-2/3/4 | 能处理任何文本，包括没见过的词和 emoji |
| **权重绑定（Weight Tying）** | GPT-2/3 | 节省 30% 参数，改善训练信号 |
| **混合精度（Mixed Precision）** | 所有生产级 LLM | 速度翻倍、内存减半、质量不变 |

> ℹ️ GPT-4 和 Claude 的架构是私有/未公开的。本指南教的是最佳公开确认架构：LLaMA 3、Mistral 和 Qwen 2.5 所使用的方案。

---

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/zhangrr/how-to-train-your-gpt.git
cd how-to-train-your-gpt

# 2. 创建虚拟环境
python -m venv gpt_env
source gpt_env/bin/activate          # Mac/Linux
# gpt_env\Scripts\activate           # Windows

# 3. 安装依赖（CPU 版本 — GPU 版本见下方）
pip install torch tiktoken datasets numpy matplotlib --index-url https://download.pytorch.org/whl/cpu

# 4. 验证 GPU（可选但推荐）
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 5. 开始阅读！
open chapters/00_overview_zh.md
```

运行训练脚本：

```bash
python main_zh.py
```

默认使用小型配置（d_model=256，4 层）。在 CPU 上训练只需几分钟。如果想用 GPT-2 规模的配置（1.51 亿参数，768 维，12 层），请编辑 `main_zh.py` 中的配置并取消注释较大的配置项。

> 💻 默认配置使用小型模型（d_model=256，4 层，1700 万参数），几分钟就能在 CPU 上跑完。完整 GPT-2 规模（1.51 亿参数，768 维，12 层）需要编辑 `main_zh.py` 中的配置并取消注释较大的配置项。那个需要 GPU。

---

## 📓 Jupyter Notebooks

除了教科书，核心章节（第 2-9 章）都有配套的 notebook 可以实时运行。它们去掉了大段解释，给你纯净、干净的代码，从头到尾一气呵成。如果说教科书教你"为什么"，那 notebook 让你"亲眼看到"。

我们会在一个非常小的数据集上跑完整个项目，这样你可以在几分钟内（而不是几周）看到训练过程。每个 notebook 都是自包含的——打开它，运行所有单元格，你就能实时看到模型在学习。

```bash
# 安装所有需要的东西
pip install jupyter tiktoken torch numpy datasets matplotlib --index-url https://download.pytorch.org/whl/cpu

# 从第 2 章（分词）开始
jupyter notebook notebooks/02_tokenization_zh.ipynb
```

Notebook 放在 `notebooks/` 目录下，每章一个。打开任意一个，点击 **Cell → Run All** 即可。

---

## 📖 如何阅读

每一章都遵循相同的 **4 步结构**：

| 步骤 | 形式 | 目的 |
|---|---|---|
| 1️⃣ **类比** | 大白话，五岁小孩能听懂 | 在接触数学之前先建立直觉 |
| 2️⃣ **实例演算** | 用真实数字一步步走完 | 精确看到发生了什么 |
| 3️⃣ **带注释的代码** | 每一行：`做什么` + `为什么` | 理解每个设计决策 |
| 4️⃣ **图示** | Mermaid 流程图或 ASCII 图 | 可视化数据流 |

> 💡 **小贴士：** 代码看不懂？跳回类比。数学搞不清？跳到实例演算。

---

## ✨ 这份指南有什么不同

| 方面 | 😴 典型教程 | 🔥 本指南 |
|---|---|---|
| **解释深度** | "注意力帮助模型聚焦" | 8 步实例演算 + 真实数字 + 方差推导 + 因果掩码可视化 |
| **代码注释** | 很少或没有 | 每一行都有：做什么 + 为什么 |
| **现代技术** | GPT-2 风格（2019） | LLaMA 3 风格（2024）：RoPE、RMSNorm、SwiGLU |
| **训练** | 用 HuggingFace Trainer | 完整自定义循环：AdamW、余弦预热、混合精度、梯度累积 |
| **推理** | `model.generate()` | 温度、top-k、top-p、束搜索、KV 缓存逐一讲解 |
| **目标读者** | ML 工程师 | 零 ML 经验的 Python 开发者 |
| **图示** | 没有 | Mermaid 流程图 + ASCII 矩阵 + 实例演算 |

---

## 🎯 你将获得的技能

- ✅ 解释 GPT-4 如何用 BPE 对文本分词
- ✅ 理解为什么 RoPE、RMSNorm 和 SwiGLU 取代了旧技术
- ✅ 手动计算一个 3-token 句子的注意力分数
- ✅ 调试 Transformer 训练循环（loss 飙升、loss 不动、过拟合）
- ✅ 为不同场景选择采样参数（temperature、top_k、top_p）
- ✅ 理解为什么 KV 缓存对生产推理至关重要
- ✅ 自信地阅读现代 ML 论文（你会认出里面的每个组件）

---

## 🔮 学完之后的下一步

| 实验 | 改什么 | 你将学到什么 |
|---|---|---|
| **更大的模型** | `num_layers` 12 → 24 | 深度如何提升推理能力 |
| **更多数据** | 加入 BookCorpus、C4、The Pile | 数据质量和多样性的影响 |
| **Flash Attention** | 安装 `flash-attn`，替换注意力实现 | 训练快 2-5 倍，上下文更长 |
| **分组查询注意力（GQA）** | 设置 `num_kv_heads` < `num_heads` | Mistral 如何实现高效推理 |
| **LoRA 微调** | 添加低秩适配器层 | 不用全量重训就能定制模型 |
| **RLHF / DPO** | 添加奖励模型训练 | ChatGPT 如何学会遵循指令 |
| **KV 缓存** | 实现持久化键值存储 | 文本生成快 500 倍 |
| **混合专家（MoE）** | 将 token 路由到不同的 FFN 专家 | GPT-4 如何扩展到万亿参数 |

---

## 📁 文件结构

```
📦 how-to-train-your-gpt/
├── 📄 README.md                       ← 你在这里
└── 📂 chapters/
    ├── 🏠 00_overview_zh.md           ← 什么是 GPT？为什么要自己造一个？
    ├── 🔧 01_setup_zh.md              ← 安装工具、GPU vs CPU、虚拟环境基础
    ├── 🔪 02_tokenization_zh.md       ← BPE 详解、EOS token、emoji 处理
    ├── 🧊 03_embeddings_zh.md         ← 数字如何变成语义，king − man + woman
    ├── 📍 04_positional_encoding_zh.md ← RoPE 数学、数值示例、theta
    ├── 🧠 05_attention_zh.md          ← ⭐ 核心（713 行）。Q、K、V，缩放，因果掩码
    ├── 🧱 06_transformer_block_zh.md  ← RMSNorm、SwiGLU、残差、pre-norm vs post
    ├── 🏗️ 07_gpt_model_zh.md          ← 完整 1.51 亿参数模型、权重绑定、logits 解释
    ├── 🏋️ 08_training_zh.md           ← 交叉熵、反向传播、AdamW、余弦预热
    ├── 🎤 09_inference_zh.md          ← KV 缓存、温度、top-k/p、束搜索
    ├── 📜 10_full_script_zh.md        ← 可运行的 main_zh.py
    └── 📊 11_glossary_zh.md           ← 架构溯源、参数分解
```

---

<p align="center">
  <i>"任何被充分解释的技术都与魔法无异——直到你亲手把它造出来。"</i>
</p>

<p align="center">
  <sub>⭐ 觉得有用就给个 Star | 🐛 欢迎提 Issue 和 PR | 📖 学习愉快！</sub>
</p>
