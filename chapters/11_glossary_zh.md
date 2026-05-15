# 第 11 章 —— 现代技术术语表

## 完整架构图

```mermaid
graph TD
    T["输入 Token"] --> E["Token 嵌入"]
    E --> L["× N 个 Transformer 块"]

    subgraph Block["一个 Transformer 块"]
        IN["输入 x"] --> N1["RMSNorm"]
        N1 --> A["多头注意力<br/>+ RoPE + 因果掩码"]
        A --> R1(("+"))
        IN --> R1
        R1 --> N2["RMSNorm"]
        N2 --> F["SwiGLU 前馈网络<br/>d_model -> 4x -> d_model"]
        F --> R2(("+"))
        R1 --> R2
    end

    L --> FN["最终 RMSNorm"]
    FN --> H["语言模型头 -> vocab_size"]
```

## 技术总结

| 技术 | 旧方法 | 现代方法 | 为什么更好 |
|---|---|---|---|
| **位置编码（Positional Encoding）** | 可学习的（GPT-2）或正弦/余弦 | **RoPE**（LLaMA、Mistral） | 相对位置，任意长度 |
| **归一化** | LayerNorm | **RMSNorm**（LLaMA） | 快约 15%，效果相当 |
| **激活函数** | ReLU 或 GELU | **SwiGLU**（PaLM、LLaMA） | 大规模下表现更好 |
| **归一化位置** | Post-Norm（子层之后） | **Pre-Norm**（GPT-3、LLaMA） | 训练稳定性大幅提升 |
| **优化器** | SGD 或 Adam | **AdamW**（解耦权重衰减） | 更好的泛化能力 |
| **学习率调度** | 恒定或阶梯式 | **余弦退火 + 预热** | 更平滑的收敛 |
| **精度** | Float32 | **bfloat16 混合精度** | 2 倍速度，一半内存 |
| **梯度裁剪** | 无或临时方案 | **最大范数 1.0** | 防止梯度爆炸 |
| **权重初始化** | Xavier 均匀 | **Normal(0, 0.02)** | GPT 系列标准 |
| **权重绑定** | 嵌入和输出分开 | **共享权重** | 更少参数，更强信号 |
| **训练目标** | 掩码语言模型（BERT） | **下一个 token 预测** | 支持文本生成 |

## 参数量分解

我们的 151M 模型（LLaMA 风格，使用 SwiGLU）：

```
Token 嵌入:  vocab_size x d_model = 50,257 x 768 = 38,597,376

每个 Transformer 块（共 12 个）：
  注意力 QKV:    3 x 768 x 768 = 1,769,472
  注意力输出:    768 x 768     =   589,824
  SwiGLU w1:     768 x 3072    = 2,359,296
  SwiGLU w2:     768 x 3072    = 2,359,296
  SwiGLU w3:     3072 x 768    = 2,359,296
  RMSNorm x2:    768 + 768     =     1,536
  每块合计:                    = 9,438,720

12 个块:  12 x 9,438,720       = 113,264,640

最终 RMSNorm:                  =       768
语言模型头: 与嵌入共享          =         0（权重绑定！）

总计: 38,597,376 + 113,264,640 + 768 = 151,862,784 参数

对比：标准 GPT-2（不用 SwiGLU，使用 GELU 前馈网络）
约有 ~124M 参数。SwiGLU 额外增加了约 28M 参数，
因为它用 3 个门控权重矩阵替代了 2 个前馈权重矩阵。
```

## 你构建了什么

通过跟随本教程，你构建了一个 **LLaMA 风格的纯解码器 Transformer**，使用了最佳的公开记录技术：

- 一个 **BPE 分词器**（与 GPT-2/3/4 相同的算法）
- 一个带有现代改进的 **Transformer**：
  - 多头注意力 + **RoPE** 位置编码（LLaMA、Mistral、Qwen）
  - **RMSNorm** 归一化（LLaMA、Mistral、Gemma）
  - **SwiGLU** 激活函数（PaLM、LLaMA、Gemini）
  - **Pre-Norm** 残差连接（GPT-3、所有现代模型）
  - **权重绑定**：嵌入和输出共享（GPT-2/3）
  - **因果掩码**：用于自回归训练（所有 GPT 系列模型）
- 一个**完整的训练流水线**：
  - AdamW + 解耦权重衰减
  - 余弦学习率调度 + 预热
  - 梯度累积
  - 混合精度（bfloat16）
  - 梯度裁剪
  - 检查点保存
- 一个**推理引擎**：
  - 温度缩放
  - Top-K 和 Top-P 采样

## 下一步

| 实验 | 修改什么 | 你将学到什么 |
|---|---|---|
| 更大的模型 | 增加层数、d_model | 规模如何提升质量 |
| 更多数据 | 完整 WikiText + BookCorpus | 数据质量的影响 |
| Flash Attention | 替换为 flash_attn | 2-5 倍加速，更长上下文 |
| 分组查询注意力 | 减少 KV 头数 | 高效推理 |
| LoRA 微调 | 添加低秩适配器 | 不需完整训练即可微调 |
| KV 缓存 | 缓存键值对 | 100 倍更快的生成 |
| 混合专家 | 将 token 路由到不同专家 | GPT-4 如何扩展 |

## 架构溯源表

| 技术 | GPT-2 (2019) | GPT-3 (2020) | LLaMA (2023) | LLaMA 3 / Mistral / Qwen 2.5 (2024-25) | GPT-4 / Claude |
|---|---|---|---|---|---|
| 纯解码器 | 是 | 是 | 是 | 是 | 可能 |
| 可学习位置编码 | 是 | 是 | 否 | 否 | 未知 |
| **RoPE** | 否 | 否 | 是 | 是 | 未知 |
| LayerNorm | 是 | 是 | 否 | 否 | 未知 |
| **RMSNorm** | 否 | 否 | 是 | 是 | 未知 |
| GELU | 是 | 是 | 否 | 否 | 未知 |
| **SwiGLU** | 否 | 否 | 是 | 是 | 未知 |
| Pre-Norm | 否 | 是 | 是 | 是 | 可能 |
| 权重绑定 | 是 | 可能 | 是 | 是 | 未知 |
| AdamW | 否 | 是 | 是 | 是 | 可能 |

> **总结：** 本指南教授的是 **LLaMA 3 / Mistral / Qwen 2.5 架构**——公开记录的最先进技术。GPT-4 和 Claude 可能使用相似或不同的技术；我们无从得知。但上面列出的每个模型都建立在相同的 Transformer 基础之上，所以通过学习这个架构，你就理解了所有现代大语言模型背后的核心原理。

## 常见缩写对照表

| 缩写 | 全称 | 中文 |
|---|---|---|
| LLM | Large Language Model | 大语言模型 |
| MHA | Multi-Head Attention | 多头注意力 |
| GQA | Grouped Query Attention | 分组查询注意力 |
| FFN | Feed-Forward Network | 前馈网络 |
| BPE | Byte Pair Encoding | 字节对编码 |
| KV | Key-Value | 键值（缓存） |
| RoPE | Rotary Position Embedding | 旋转位置编码 |
| RMSNorm | Root Mean Square Normalization | 均方根归一化 |
| SwiGLU | Swish-Gated Linear Unit | Swish 门控线性单元 |
| EOS | End of Sequence | 序列结束符 |
| OOM | Out of Memory | 显存/内存不足 |
| FP16/BF16 | Float16 / BFloat16 | 半精度浮点数 |

---

**上一章：** [第 10 章 —— 完整脚本](10_full_script_zh.md)
**从头开始：** [第 0 章 —— 概述](00_overview_zh.md)
