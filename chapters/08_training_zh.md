# 第 8 章 —— 训练流程

## "训练"到底是什么？

训练一个语言模型就像教一个孩子阅读：

1. 给他看句子的开头："猫坐在"
2. 让他猜下一个词（GPT 的方式：预测下一个 token）
3. 如果猜对了 → 很好，不需要改变
4. 如果猜错了 → 纠正他，他稍微调整自己的理解
5. 用数百万个句子重复数百万次

从数学上讲，这就是**梯度下降**：模型做出预测，衡量它错了多少（损失），然后稍微调整它的 1.51 亿个参数，使下次错得更少。

## 训练循环 —— 可视化

```mermaid
flowchart TD
    A["📥 获取一批文本<br/>'The cat sat on the mat'"] --> B["🔢 分词<br/>[464, 3797, 3332, 319, 262, 2603]"]
    B --> C["➡️ 前向传播<br/>模型预测：P(mat|The cat sat on the)"]
    C --> D["📉 计算损失<br/>预测错了多少？"]
    D --> E["⬅️ 反向传播（Backpropagation）<br/>计算：'我应该如何改变<br/>每个权重来减少损失？'"]
    E --> F["📈 更新权重（AdamW）<br/>将每个权重稍微移向<br/>减少损失的方向"]
    style A fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style D fill:#c62828,stroke:#b71c1c,color:#ffffff
    style F fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

## 交叉熵损失（Cross-Entropy Loss）—— 数学原理

### 损失实际衡量什么

给定模型对下一个词的预测：

```
真实的下一个词："mat"（token ID 2603）

模型预测的概率：
  "mat":   0.45  ← 模型认为 "mat" 有 45% 的概率
  "rug":   0.30  ← 30% 的概率是 "rug"
  "floor": 0.15  ← 15% 的概率
  "table": 0.07  ← 7% 的概率
  "dog":   0.03  ← 3% 的概率是某个随机词
```

这个预测的**交叉熵损失（Cross-Entropy Loss）**：
```
loss = -log(P("mat")) = -log(0.45) = 0.799
```

如果模型更有信心：
```
P("mat") = 0.95  →  loss = -log(0.95) = 0.051  ← 好多了！
```

如果模型错了且很自信：
```
P("mat") = 0.01  →  loss = -log(0.01) = 4.605  ← 糟糕透了！
```

### 完整的交叉熵公式

对于单个预测，真实类别为 `y`，预测概率为 `p`：
```
Loss = -log(p_y)
```

对于一批 `N` 个预测：
```
Loss = -(1/N) Σ log(p_y_true)
```

这正是 `F.cross_entropy(logits, targets)` 所计算的。它：
1. 应用 softmax 将 logits → 概率
2. 取正确类别概率的负对数
3. 在 batch 中所有 token 上取平均

### 为什么用 -log？为什么不直接用错误率？

| 方法 | 公式 | 梯度信号 |
|---|---|---|
| 错误率 | 错了为 1，对了为 0 | 零梯度——无法优化 |
| -log(p) | -log(0.45) = 0.80 | 平滑梯度——容易优化 |
| -(1-p) | -(1-0.45) = -0.55 | 对自信的错误答案信号较弱 |

`-log(p)` 有一个特殊性质：我们错得越多，梯度就越强。如果 `p=0.01`，梯度比 `p=0.99` 时大 100 倍。这意味着模型从最大的错误中学得最快。

## 反向传播（Backpropagation）—— 通俗解释

"模型是一个有 1.51 亿个旋钮的大型数学函数。我们想找到每个旋钮应该往哪个方向转，才能让损失变小。"

### 链式法则类比

想象你在烘焙，蛋糕出来太甜了。你需要减少糖。但你不知道减少 1 克糖对甜度有多大影响。你也不知道减少 1 单位甜度对"蛋糕质量分数"有多大影响。

```
∂(quality)     ∂(quality)     ∂(sweetness)
──────────  =  ──────────  ×  ───────────
  ∂(sugar)      ∂(sweetness)    ∂(sugar)
  
  "糖对            "甜度对         "糖对
   质量的           质量的          甜度的
   影响             影响            影响
   有多大？"         有多大？"        有多大？"
```

反向传播（Backpropagation）将这个链式法则**反向应用于整个模型**——从损失，经过每一层，回到嵌入——计算每个参数对误差的贡献有多大。

### 不用微积分：直觉理解

```python
# 想象这在训练循环中：
loss = F.cross_entropy(predictions, targets)  # "我们错了多少？"
loss.backward()                                 # "找出我们为什么错了"

# backward() 之后，每个参数现在都有一个 .grad 属性：
print(model.token_embedding.weight.grad[9246, 42])
# → 0.000342  "如果我们将 embedding cat[42] 增加 0.001，
#              损失会减少 0.000342"
```

## 使用 AdamW 的梯度下降

### 简单梯度下降

```
weight = weight - learning_rate × gradient
```

这就像："如果梯度说'往左走'，就往左迈一小步。"

### AdamW —— 三项改进

1. **动量（β₁ = 0.9）：** 记住方向。就像一个球滚下山坡——它会加速。这平滑了噪声梯度。

2. **自适应学习率（β₂ = 0.95）：** 每个参数根据它移动了多少获得自己的学习率。很少变化的参数获得更大的步长。来回震荡的参数获得更小的步长。

3. **解耦权重衰减：** 直接将权重缩小到零附近（防止它们增长过大）。与原始 Adam 不同，这与梯度缩放是分开的。

```
AdamW 更新步骤：
  momentum       = β₁ × old_momentum + (1-β₁) × gradient
  velocity       = β₂ × old_velocity + (1-β₂) × gradient²
  corrected_m    = momentum / (1 - β₁^t)     （偏差校正）
  corrected_v    = velocity / (1 - β₂^t)     （偏差校正）
  weight         = weight (1 - lr × weight_decay)  （解耦！）
  weight         = weight - lr × corrected_m / (√corrected_v + ε)
```

## 混合精度（Mixed Precision）训练

### Float32 vs BFloat16 vs Float16

| 格式 | 位数 | 指数位 | 尾数位 | 范围 | 精度 |
|---|---|---|---|---|---|
| Float32 | 32 | 8 | 23 | ±3.4 × 10³⁸ | 7 位十进制 |
| Float16 | 16 | 5 | 10 | ±65,504 | 3 位十进制 |
| **BFloat16** | 16 | 8 | 7 | ±3.4 × 10³⁸ | 2 位十进制 |

**为什么选 BFloat16：** 与 float32 相同的范围（不会溢出！），但内存减半，矩阵乘法速度翻倍。精度比 float16 低，但神经网络不需要高精度——它们对舍入很鲁棒。

**我们的方法：** 前向传播用 bfloat16（快），主权重保持 float32（更新精确）。

```python
# autocast 上下文：在安全的地方自动使用 bfloat16
with torch.amp.autocast("cuda", enabled=use_amp):
    _, loss = model(input_ids, targets=target_ids)

# scaler 处理 float16 的损失缩放，bfloat16 在现代 GPU 上不需要
# 但为了兼容性而包含
scaler.scale(loss).backward()
scaler.step(optimizer)
```

## 梯度累积（Gradient Accumulation）

**问题：** 你想要有效 batch size 为 32，但 GPU 只能装下 batch size 为 4。

**解决方案：** 用 batch=4 运行 4 次前向传播，累积梯度（求和），然后做一次优化器（Optimizer）步骤。这在数学上等价于 batch=32。

```python
# 不这样做：
for batch_32 in data:  # GPU 内存装不下！
    loss = model(batch_32)
    loss.backward()
    optimizer.step()

# 我们这样做：
for i in range(4):
    loss = model(batch_4)           # batch_4 能装进内存
    (loss / 4).backward()           # 缩放：每个 batch 贡献 1/4
                                    # 梯度在 .grad 属性中累积
optimizer.step()                    # 对所有 4 个 mini-batch 做一次更新
optimizer.zero_grad()              # 为下一个累积周期重置
```

## 过拟合 —— 模型"死记硬背"

**表现：** 训练损失持续下降，但生成的文本变差——重复、无意义，或逐字复制训练数据。

**原因：** 模型记住了训练数据，而不是学习通用的语言模式。

**如何防止：**
| 技术 | 如何帮助 |
|---|---|
| **Dropout (0.1)** | 训练时随机禁用 10% 的神经元——强制冗余 |
| **权重衰减 (0.1)** | 保持权重较小——大权重 → 记忆化 |
| **大型多样化数据集** | 更多数据 → 更难记住所有内容 |
| **早停** | 当验证损失不再改善时停止训练 |
| **梯度裁剪** | 防止少数样本主导权重更新 |

## 完整训练代码

### 数据集

```python
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    是什么：通过将文本分割成训练块来准备文本数据。
    为什么：模型学习预测下一个 token。每个块
         提供用于下一 token 预测的输入-目标对。

         每个样本：所有位置 t 的 input[t] 和 target[t+1]。
         这被称为"教师强制"——我们在训练时
         为每个位置展示正确答案。
    """

    def __init__(self, texts: list[str], tokenizer, max_seq_len: int = 1024):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # ===== 用 EOS 分隔符连接所有文本 =====
        # 为什么：EOS 防止模型学习不相关文档之间的
        #      虚假关联。
        all_tokens = []
        for text in texts:
            tokens = tokenizer.encode(text)
            all_tokens.extend(tokens)
            all_tokens.append(tokenizer.eos_token_id)  # 文档边界标记

        self.tokens = torch.tensor(all_tokens, dtype=torch.long)
        print(f"Total tokens in dataset: {len(self.tokens):,}")

    def __len__(self) -> int:
        """块的数量。每个使用 max_seq_len+1 个 token。"""
        return (len(self.tokens) - 1) // self.max_seq_len

    def __getitem__(self, idx: int) -> tuple:
        """
        返回一个块的 (input_ids, target_ids)。
        目标偏移 1 个位置：

        tokens:    [The,  cat,  sat,  on,   the,  mat,  EOS,  The,  dog,  ...]
        idx=0:     [The,  cat,  sat,  on,   the]     ← input_ids
                   [cat,  sat,  on,   the,  mat]     ← target_ids（偏移后）
        """
        start = idx * self.max_seq_len
        end = start + self.max_seq_len
        input_ids = self.tokens[start:end]
        target_ids = self.tokens[start + 1 : end + 1]
        return input_ids, target_ids
```

### 数据加载

```python
from datasets import load_dataset


def load_training_data(max_samples: int = None):
    """下载 WikiText-103 —— 干净的维基百科文本。"""
    print("Loading dataset: wikitext-103-raw-v1...")
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    texts = [item["text"] for item in dataset if item["text"].strip()]
    if max_samples:
        texts = texts[:max_samples]
    print(f"Loaded {len(texts):,} documents")
    return texts
```

### 学习率调度器

```python
import math


class CosineWarmupScheduler:
    """
    是什么：三阶段学习率调度。
    为什么：热身（warmup）防止早期不稳定。余弦退火（Cosine Schedule）提供
         平滑收敛。最小值下限防止学习率为零。

    阶段 1（热身）：    LR: 0 → max_lr（在 warmup_steps 内线性增加）
    阶段 2（衰减）：    LR: max_lr → min_lr（余弦曲线）
    阶段 3（最小值）：  LR: min_lr（常数）
    """
    def __init__(self, optimizer, warmup_steps, max_steps, max_lr=3e-4, min_lr=1e-5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.current_step = 0

    def get_lr(self) -> float:
        step = self.current_step
        if step < self.warmup_steps:
            return self.max_lr * step / self.warmup_steps
        if step < self.max_steps:
            progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        return self.min_lr

    def step(self):
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_step += 1

    def state_dict(self):
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
```

### 优化器（Optimizer）

```python
def create_optimizer(model, config):
    """
    是什么：带有两个参数组（有/无权重衰减）的 AdamW。
    为什么：归一化层和偏置不应该有权重衰减——它
         会将它们推向零，破坏归一化。

    组 1（weight_decay > 0）：线性层权重、嵌入
    组 2（weight_decay = 0）：偏置、RMSNorm、LayerNorm
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() <= 1 or "norm" in name.lower() or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
    )
```

### 训练循环

```python
import torch
import time
import os


def train(model, train_dataset, config, device, save_dir="checkpoints"):
    """
    是什么：主训练循环。
    为什么：迭代执行：前向 → 反向 → 更新，定期记录日志和保存。
    """
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    model.train()

    dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, drop_last=True, num_workers=4, pin_memory=True,
    )

    optimizer = create_optimizer(model, config)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=config.warmup_steps,
        max_steps=config.max_steps, max_lr=config.learning_rate,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    step = 0
    total_loss = 0.0
    log_steps = 0          # 追踪自上次日志以来的实际步数
    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training! Params: {model.get_num_params():,} | Device: {device}")
    print(f"Effective batch: {config.batch_size * config.grad_accum_steps}")
    print(f"{'='*60}\n")

    while step < config.max_steps:
        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            if step >= config.max_steps:
                break

            input_ids = input_ids.to(device, non_blocking=True)
            target_ids = target_ids.to(device, non_blocking=True)

            # ===== 前向：预测下一个 token，衡量误差 =====
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, loss = model(input_ids, targets=target_ids)
            loss = loss / config.grad_accum_steps

            # ===== 反向：计算如何改进 =====
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * config.grad_accum_steps
            log_steps += 1

            # ===== 更新：每 grad_accum_steps 步，执行优化 =====
            if (batch_idx + 1) % config.grad_accum_steps == 0:
                if use_amp and scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if use_amp and scaler is not None:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()
                step += 1

                # 每 100 步记录日志
                if step % 100 == 0 or step == 1:
                    avg_loss = total_loss / log_steps
                    elapsed = time.time() - start_time
                    tps = (step * config.batch_size * config.grad_accum_steps
                           * config.max_seq_len) / elapsed
                    print(f"Step {step:>6,}/{config.max_steps:,} | "
                          f"Loss: {avg_loss:.4f} | LR: {scheduler.get_lr():.2e} | "
                          f"Toks/sec: {tps:,.0f}")
                    loss_history.append((step, avg_loss))
                    total_loss = 0.0
                    log_steps = 0

                # 每 5000 步保存检查点
                if step % 5000 == 0:
                    checkpoint = {
                        "step": step, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "loss": avg_loss, "config": config,
                    }
                    torch.save(checkpoint, f"{save_dir}/checkpoint_step_{step}.pt")
                    print(f"   Saved checkpoint at step {step}")
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        torch.save(checkpoint, f"{save_dir}/best_model.pt")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {total_time/60:.1f} min | Best loss: {best_loss:.4f}")
    print(f"{'='*60}\n")
    return loss_history


def plot_loss(loss_history, save_path="loss_curve.png"):
    """
    是什么：可视化训练进度。
    为什么：损失曲线可以诊断问题：
         ↘ 稳定下降：训练正常
         → 平线：停滞（提高 LR，检查数据）
         ↗ 上升：过拟合（增加 dropout、权重衰减）
         ⚡ 尖峰：不稳定（降低 LR，延长热身）
    """
    import matplotlib.pyplot as plt
    steps, losses = zip(*loss_history)
    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses)
    plt.xlabel("Training Step"); plt.ylabel("Loss")
    plt.title("GPT Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Loss curve saved to {save_path}")
```

---

**上一章：** [第 7 章 —— GPT 模型](07_gpt_model_zh.md)
**下一章：** [第 9 章 —— 推理](09_inference_zh.md)

---
