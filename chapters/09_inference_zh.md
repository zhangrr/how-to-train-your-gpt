# 第 9 章 —— 推理（Inference）：让模型开口说话

## 生成与训练有何不同

| 方面 | 训练 | 推理（生成） |
|---|---|---|
| **目标** | 学会正确预测下一个 token | 实际生成新文本 |
| **输入** | 带有目标的完整序列 | 仅有提示词（无目标） |
| **教师强制** | 是 —— 展示正确答案 | 否 —— 模型自己生成未来 |
| **前向传播** | 对整个序列做一次 | 每个新 token 做一次 |
| **速度** | 快（批量并行） | 慢（逐 token 顺序生成） |
| **因果掩码** | 防止看到未来 token | 未来 token 根本不存在 |
| **Dropout** | 激活（用于正则化） | 禁用（确保输出确定性） |
| **梯度** | 有（反向传播） | 无（不进行学习） |

## 朴素生成循环

我们最简单的实现（每一步都遍历所有 token）：

```python
for _ in range(max_new_tokens):
    # 每次都重新计算整个序列！ ← 浪费！
    logits, _ = model(input_ids)           # 处理所有 token
    next_token = sample(logits[:, -1, :])  # 只使用最后一个预测
    input_ids = torch.cat([input_ids, next_token], dim=1)
```

**问题：** 当我们添加第 501 个 token 时，第 0 个 token 已经被处理了 499 次！

## KV 缓存（KV Cache）—— 最大的加速手段

### 核心洞察

在自回归生成过程中，之前计算的 Key 和 Value 不会改变。无论我们是在预测第 1 个 token 还是第 500 个 token，第 0 个 token 的 K 和 V 始终相同。

**没有 KV 缓存：** 每一步都为所有 token 重新计算 K 和 V。  
**有 KV 缓存：** 只为新 token 计算 K、V，追加到缓存中，复用旧的。

```
步骤 1: 处理 "The"           → 将 K["The"], V["The"] 存入缓存
步骤 2: 处理 "cat"           → 复用 "The" 的 K,V，计算 "cat" 的 K,V
步骤 3: 处理 "sat"           → 复用 "The","cat" 的 K,V，计算 "sat" 的
...
步骤 500: 处理 "mat"         → 复用 499 个 token 的 K,V，只计算 1 个新的
```

### 速度提升

| 序列长度 | 无 KV 缓存 | 有 KV 缓存 | 加速比 |
|---|---|---|---|
| 100 | 5,050 次运算 | 100 次运算 | 50× |
| 500 | 125,250 次运算 | 500 次运算 | 250× |
| 1000 | 500,500 次运算 | 1000 次运算 | 500× |
| 4096 | 8.3M 次运算 | 4096 次运算 | **2048×** |

生成的文本越长，KV 缓存的作用越大！

### 内存开销

KV 缓存存储 `2 * num_layers * num_heads * seq_len * head_dim` 个浮点数：

对于 GPT-2 small 生成 1000 个 token：
```
2 × 12 × 12 × 1000 × 64 = 18,432,000 个浮点数
= 18.4M × 4 字节 (float32) = 73.7 MB
= 18.4M × 2 字节 (bfloat16) = 36.8 MB
```

对于小模型来说可以接受，但对于 GPT-3（96 层，96 个头）× 4096 个 token：
```
2 × 96 × 96 × 4096 × 128 = 96.6 亿个浮点数 = 38.6 GB！
```

这就是为什么长上下文推理需要巨大的 GPU 显存或内存高效的 KV 缓存技术。

### KV 缓存实现概念

```python
# 简化的 KV 缓存（概念性 —— 非完整实现）
class GPTWithKVCache(GPT):
    def generate_with_cache(self, input_ids, max_new_tokens):
        # 预填充：处理提示词，存储 K,V
        kv_cache = []  # 每层一个 (K, V) 元组的列表
        
        # 第一次前向传播：处理完整提示词
        logits, new_kv = self.forward_with_cache(input_ids, kv_cache=None)
        kv_cache = new_kv  # 存储以供复用
        
        for _ in range(max_new_tokens):
            next_token = sample(logits[:, -1, :])
            # 只对新 token 做前向传播，复用缓存的 K,V
            logits, new_kv = self.forward_with_cache(
                next_token.unsqueeze(1),  # 只有 1 个新 token！
                kv_cache=kv_cache
            )
            kv_cache = new_kv  # 将新的 K,V 追加到缓存
            input_ids = torch.cat([input_ids, next_token], dim=1)
```

## 采样（Sampling）策略 —— 如何选择下一个 Token

### 贪婪解码（Greedy Decoding）（temperature = 0）

始终选择概率最高的那个 token。

```
提示词: "The cat sat on the"
Logits: [mat: 9.2,  rug: 8.1,  floor: 3.2,  bed: 1.1, ...]
          ↑ 总是选这个
结果: "The cat sat on the mat. The cat sat on the mat. The cat..."  ← 重复！
```

**问题：** 确定性 → 相同提示词总是给出相同输出。容易重复。

### 温度（Temperature）采样

在 softmax 之前缩放 logits。温度越低 = 分布越尖锐（选择越确定）。温度越高 = 分布越平坦（越随机）。

```python
# 温度对一个简单分布的影响：
logits = [2.0, 1.0, 0.5, 0.1]  # 4 个候选 token

# T = 0.5（冷 —— 确定性强）：
scaled = [2.0/0.5, 1.0/0.5, 0.5/0.5, 0.1/0.5]  # → [4.0, 2.0, 1.0, 0.2]
probs  = softmax([4.0, 2.0, 1.0, 0.2])          # → [0.86, 0.12, 0.02, 0.00]
# Token 0 有 86% 的概率 —— 非常确定！

# T = 1.0（标准）：
probs = softmax([2.0, 1.0, 0.5, 0.1])           # → [0.56, 0.21, 0.13, 0.10]
# Token 0 = 56% —— 均衡分布

# T = 2.0（热 —— 有创意）：
scaled = [2.0/2.0, 1.0/2.0, 0.5/2.0, 0.1/2.0]  # → [1.0, 0.5, 0.25, 0.05]
probs  = softmax([1.0, 0.5, 0.25, 0.05])         # → [0.36, 0.22, 0.22, 0.20]
# 更平坦 —— token 0 只有 36%，token 2 和 3 也有竞争力
```

**相同提示词，不同温度：**

```
T=0.2（聚焦）:  "The capital of France is Paris, which is located in the Île-de-France region."
T=0.8（均衡）: "The capital of France is Paris, a city known for its art, cuisine, and the Eiffel Tower."
T=1.5（创意）: "The capital of France is Paris, where baguettes dream of becoming croissants under moonlight."
```

### Top-K 采样

只考虑概率最高的 K 个 token，其余全部设为概率 0。

```
K=50: 只保留前 50 个 token。好的默认值 —— 过滤掉明显的无意义内容。
K=10: 激进过滤。倾向于重复但不会产生无意义内容。
K=1:  等同于贪婪解码（总是选第 1 名）。
```

### Top-P（核采样，Nucleus Sampling）

只考虑累积概率超过 P 的最小 token 集合。

```
按概率排序的 token: [0.45, 0.22, 0.13, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01]

Top-P = 0.9:
  累积: 0.45+0.22+0.13+0.08+0.05 = 0.93 > 0.9
  保留前 5 个 token，丢弃其余。

Top-P = 0.5:
  累积: 0.45+0.22 = 0.67 > 0.5
  保留前 2 个 token。
```

**为什么 Top-P 优于 Top-K？** Top-P 能自适应模型的置信度：
- 如果模型非常确定：保留少量 token（尖锐分布）
- 如果模型不确定：保留更多 token（平坦分布）

Top-K 无论置信度如何，始终保留恰好 K 个 token。

### 束搜索（Beam Search）

不是每次只选一个 token，而是维护多个"束"（候选序列）：

```
束宽 = 3:

步骤 1: "The" → 3 个最佳下一个 token: ["cat"(0.3), "dog"(0.2), "man"(0.1)]
步骤 2: "The cat" → 3 个最佳续写: ["sat"(0.4), "is"(0.2), "was"(0.15)]
        "The dog" → 3 个最佳: ["ran"(0.35), "is"(0.2), "barked"(0.1)]
        "The man" → 3 个最佳: ["walked"(0.3), "said"(0.25), "is"(0.1)]
        选择总体最优的 3 个序列:
        "The cat sat" (0.3×0.4=0.12), "The dog ran" (0.2×0.35=0.07), ...
```

**束搜索**：输出质量更高，但是确定性的（相同输入总是相同输出）且更慢。常用于翻译，不适合创意写作。

> 💡 **实现提示：** 实际代码中使用 log 概率相加（而非概率相乘），以避免连续乘法导致的数值下溢。即 `log(0.3) + log(0.4) = -1.20 + -0.92 = -2.12`，等价于 `log(0.3×0.4) = log(0.12)`。

### 重复惩罚（Repetition Penalty）

在生成过程中，对已经出现过的 token 施加惩罚：

```
对于每个候选 token:
  如果 token 不在最近的历史中:
    logits 不变
  如果 token 最近出现过:
    如果 logits > 0: logits = logits / penalty    # 正分数变小（降低概率）
    如果 logits < 0: logits = logits * penalty    # 负分数更负（也降低概率）

# penalty > 1.0，典型值为 1.1 ~ 1.5
```

这可以防止模型陷入循环：`"I like cats. I like cats. I like cats..."`

### 对比表

| 策略 | 随机性 | 质量 | 速度 | 使用场景 |
|---|---|---|---|---|
| **贪婪** (T=0) | 无 | 适合事实性内容 | 快 | 翻译、代码 |
| **温度** | 可控 | 因参数而异 | 快 | 创意写作 |
| **Top-K=50** | 低到中等 | 好的默认值 | 快 | 通用生成 |
| **Top-P=0.9** | 自适应 | 好的默认值 | 快 | 聊天、对话 |
| **束搜索** | 无 | 最佳 | 慢 3-5× | 翻译、摘要 |
| **T=0.7 + Top-P=0.9** | 中等 | 很好 | 快 | 🏆 推荐默认值 |

## 完整推理代码

### 加载检查点

```python
import torch


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """
    做什么：从保存的检查点文件加载训练好的 GPT 模型。
    为什么：训练后我们保存了模型状态。要生成文本，
           需要把这个状态加载回来 —— 权重、配置，所有东西。
    """
    # 做什么：从磁盘加载检查点字典
    # 为什么：map_location 确保加载到正确的设备（CPU/GPU）
    # 安全提示：weights_only=False 允许反序列化任意 Python 对象（因为我们保存了 config dataclass）。
    #          只加载你自己训练的检查点！不要加载来源不明的 .pt 文件。
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 做什么：根据保存的配置重建模型
    model = GPT(checkpoint["config"])

    # 做什么：将训练好的权重加载到模型中
    # 为什么：state_dict 包含训练期间学到的每个参数值
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)  # 移动到 GPU
    model.eval()              # 禁用 dropout 用于推理

    print(f"Loaded model from step {checkpoint['step']}, "
          f"loss: {checkpoint['loss']:.4f}")
    return model
```

### 文本生成封装

```python
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    device: torch.device = None,
):
    """
    做什么：使用训练好的 GPT 模型从提示词生成文本。
    为什么：高层接口 —— 分词 → 生成 → 解码。

    参数指南：
      temperature: 0.2 = 事实性, 0.8 = 均衡, 1.5 = 天马行空
      top_k:       50 = 标准, 10 = 保守, 0 = 禁用
      top_p:       0.9 = 推荐, 0.5 = 窄范围, 1.0 = 禁用
    """
    device = device or next(model.parameters()).device

    # 做什么：将提示词字符串转换为 token ID
    input_ids = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long, device=device
    )

    # 做什么：运行自回归生成
    output_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    # 做什么：将生成的 token ID 转换回字符串
    return tokenizer.decode(output_ids[0].tolist())
```

### 交互式生成示例

```python
# 加载训练好的模型
model = load_checkpoint("checkpoints/best_model.pt", device)

# 测试不同的生成策略
prompts = [
    "Once upon a time, in a land far away,",
    "The secret to happiness is",
    "If I could travel anywhere in the world, I would go to",
]

for prompt in prompts:
    print(f"\n{'='*60}")
    print(f"Prompt: {prompt}")
    print(f"{'='*60}")

    # 保守 —— 适合事实性内容
    text = generate_text(
        model, tokenizer, prompt, temperature=0.3, top_k=20,
    )
    print(f"\nConservative (T=0.3, K=20):")
    print(f"  {text[:300]}")

    # 均衡 —— 好的默认值
    text = generate_text(
        model, tokenizer, prompt, temperature=0.8, top_k=50, top_p=0.9,
    )
    print(f"\nBalanced (T=0.8, K=50, P=0.9):")
    print(f"  {text[:300]}")

    # 创意 —— 适合写作
    text = generate_text(
        model, tokenizer, prompt, temperature=1.3, top_k=100, top_p=0.95,
    )
    print(f"\nCreative (T=1.3, K=100, P=0.95):")
    print(f"  {text[:300]}")
```

---

**上一章：** [第 8 章 —— 训练](08_training_zh.md)
**下一章：** [第 10 章 —— 完整脚本](10_full_script_zh.md)
