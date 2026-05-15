# 第 7 章 —— 完整 GPT 模型

## 我们要构建什么

经过前 6 章的组件学习，现在我们将它们组装成一个**完整的语言模型**。这本质上与 LLaMA 3、Mistral 和 Qwen 2.5 使用的架构相同——只是缩小了规模以适配你的 GPU。

```mermaid
graph TD
    Input["输入：Token ID<br/>[batch, seq]"] --> Emb["词元嵌入<br/>[batch, seq, d_model]"]
    Emb --> Drop["Dropout"]
    Drop --> TB1["Transformer 块 1"]
    TB1 --> TB2["Transformer 块 2"]
    TB2 --> Dots["..."]
    Dots --> TBN["Transformer 块 N"]
    TBN --> FN["最终 RMSNorm"]
    FN --> Head["语言模型头<br/>[batch, seq, vocab_size]"]
    Head --> Loss["交叉熵损失<br/>（训练时）"]
    Head --> Sample["采样下一个 Token<br/>（生成时）"]
```

## 配置 —— 你的模型"配方"

```python
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    是什么：将所有超参数集中在一处。
    为什么：修改模型大小只需改一行代码，无需在代码中到处搜索。
    """
    # ===== 架构 =====
    vocab_size: int = 50257        # 是什么：GPT-2 词表中有 50,257 个唯一 token
    d_model: int = 768             # 是什么：每个 token 变成一个 768 维向量
                                   # 为什么：越大 = 含义越细腻，计算量越大
    num_heads: int = 12            # 是什么：12 个注意力头（12 × 64 = 768）
    num_layers: int = 12           # 是什么：堆叠 12 个 Transformer 块
                                   # 为什么：越深 = 推理能力越强，训练越困难
    max_seq_len: int = 1024        # 是什么：模型一次能处理的最大 token 数

    # ===== 正则化（防止过拟合） =====
    dropout: float = 0.1           # 是什么：训练时随机禁用 10% 的神经元
    embd_dropout: float = 0.1      # 是什么：嵌入查找后立即应用的 Dropout

    # ===== 训练 =====
    learning_rate: float = 3e-4    # 是什么：权重更新的步长
    weight_decay: float = 0.1      # 是什么：惩罚过大的权重（L2 正则化）
    warmup_steps: int = 2000       # 是什么：前 2000 步逐渐增大学习率
    max_steps: int = 100000        # 是什么：总训练迭代次数
    batch_size: int = 8            # 是什么：每个 GPU 步骤处理的序列数
    grad_accum_steps: int = 4      # 是什么：梯度累积步数（有效 batch = 8×4 = 32）
    betas: tuple = (0.9, 0.95)    # 是什么：AdamW 动量系数
    eps: float = 1e-8              # 是什么：防止除以零的小常数

    def __post_init__(self):
        """验证配置一致性。"""
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )
```

### 详细解释：

#### 一、 架构 (Architecture) —— 搭建“超级工厂”的物理参数

这部分决定了你的模型有多大、有多深、脑容量有多少。

- **`vocab_size: 50257` (字典大小)**
  - **怎么用：** 决定了“入口 Embedding 表”和“出口 LM Head 表”的行数。
  - **物理直觉：** 这个模型只认识 50,257 个基本字符（Token）。如果是中文模型，这个数字可能会扩充到 10 万以上。
- **`d_model: 768` (特征维度)**
  - **怎么用：** 残差主干道的宽度，也就是那个“数据魔方”的 Z 轴（深度）。
  - **物理直觉：** 每个词进门后，都会被强制拉伸成 768 个维度的特征。数值越大，模型对词义的理解越细腻，但显存消耗也会成倍飙升。
- **`num_heads: 12` (注意力头数)**
  - **怎么用：** 将 768 维劈成 12 份，每份 64 维。
  - **物理直觉：** 我们学过的“12 个侦探组成的专案组”。各自负责追踪主谓宾、代词、情感等不同维度的线索。
- **`num_layers: 12` (层数)**
  - **怎么用：** 将我们之前学的“三明治（Attention + FFN）”原封不动地复制 12 次叠起来。
  - **物理直觉：** 摩天大楼的高度。12 层意味着它只能进行比较基础的逻辑推理（GPT-2 水平）；如果是 96 层（GPT-4 级别），它就能涌现出极度深邃的智慧。
- **`max_seq_len: 1024` (最大上下文长度)**
  - **怎么用：** 决定了 RoPE（位置编码）需要准备多少个“旋转时钟”，以及注意力矩阵（1024 x 1024）的最大尺寸。
  - **物理直觉：** 模型的“短期记忆容量”。它一次性最多只能憋 1024 个词，超过这个长度，最前面的词就会被遗忘。

------

#### 二、 正则化 (Regularization) —— 强迫模型举一反三的“失忆药”

神经网络是一种极度“偷懒”的生物。如果你让它做题，它不会去理解规律，而是倾向于**把整本题库死记硬背下来**（这叫过拟合 Overfitting）。

- **`dropout: 0.1` 和 `embd_dropout: 0.1` (随机失活)**
  - **怎么用：** 在训练的每一次前向传播中，**随机把网络中 10% 的神经元直接“毒死”（数值强制归零）**！
  - **物理直觉：** 想象一个合唱团，如果有几个主唱太强，其他人就会摸鱼（依赖特定神经元）。Dropout 就是随机在每次排练时把 10% 的人赶出去。为了保证整体声音依然宏亮，**剩下的 90% 就被迫必须自己学会唱歌**。这样训练出来的模型，抗干扰能力极强，绝不会变成只会死记硬背的书呆子。

------

#### 三、 训练 (Training) —— 踩油门的艺术

这部分参数控制着我们上一章学的“交叉熵惩罚”是如何去修改网络体内的数字的。

- **`learning_rate: 3e-4` (学习率：0.0003)**
  - **怎么用：** 决定了每次收到老师的“愤怒值（梯度）”后，参数修改的幅度有多大。
  - **物理直觉：** 踩油门的深浅。太大，车会直接冲下悬崖（越过最优解，数值爆炸）；太小，比蜗牛还慢，十年都训练不完。`3e-4` 是大模型训练界一个著名的“黄金玄学数字”。
- **`weight_decay: 0.1` (权重衰减 / L2 正则)**
  - **怎么用：** 每次更新参数时，强行把参数本身扣掉一点点。
  - **物理直觉：** 防止网络里出现某些“权力过大（数值几十万）”的超级参数。强迫所有数字保持在接近 0 的健康范围内。
- **`warmup_steps: 2000` (预热步数)**
  - **怎么用：** 在前 2000 次更新中，学习率从 0 慢慢爬升到 `3e-4`。
  - **物理直觉：** **冷启动保护！** 刚开始训练时，模型像个白痴，老师（交叉熵）发出的惩罚信号极其狂暴。如果直接全速踩油门，网络瞬间就崩了。预热就是让发动机先怠速运转一会。
- **`batch_size: 8` 和 `grad_accum_steps: 4` (硬件抠门学)**
  - **怎么用：** 理想情况下，我们希望一次看 32 句话（Batch=32）再修改一次参数，这样方向最准。但你的显卡显存太小，塞不下 32 句话的 3D 魔方！
  - **物理直觉：** 工程师的奇技淫巧——**“分期付款”**。每次只算 8 句话，算出梯度后先“攒着不更新”（存入内存）。攒够 4 次（8 x 4 = 32），然后把这 4 次的梯度加起来，统一更新一次！完美绕过了硬件限制。
- **`betas: (0.9, 0.95)` 和 `eps: 1e-8` (AdamW 优化器深层玄学)**
  - **怎么用：** 这是目前最强算法 AdamW 的核心参数。
  - **物理直觉：**
    - `betas` 是**动量（惯性）**。如果过去十次都在往东走，那这次即使信号让你往西，你也会带有往东的惯性。这能防止模型在坑坑洼洼的地方原地打转。
    - `eps` 是个极小的数，纯粹是为了防止底层除法公式里出现“除以 0”导致整个程序崩溃的防呆设计。

------

#### 四、 防呆校验 (`__post_init__`)

```python
# Python

assert self.d_model % self.num_heads == 0
```

这就是你在注意力那一章学到的硬核数学逻辑！ 如果 `d_model` 是 768，而你手贱把侦探组 `num_heads` 改成了 13。 768 没法被 13 整除，矩阵切分时就会报维度错误。这段代码在程序刚启动的第 0.1 秒就会把你拦下来，告诉你：“老大，注意力头分不均了！”

#### 有了这个类，如果你哪天买了一张超级显卡，你想把这个玩具级的 GPT-2 Small 升级成庞大的模型，你只需要把 `num_layers` 改成 32，`d_model` 改成 4096。不用改核心算法逻辑，重新运行代码，一个新的庞然大物就开始孕育了！

## 完整 GPT 模型

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT(nn.Module):
    """
    是什么：一个完整的仅解码器 Transformer 语言模型。
    为什么：这个类将我们之前构建的所有组件组合在一起：
         嵌入 → N 个 Transformer 块 → 输出投影。

         "仅解码器"意味着它从左到右生成文本
         （因果/自回归），没有编码器来查看完整序列。

         这与以下模型属于同一架构家族：
         GPT-2（12 层，768 维），GPT-3（96 层，12288 维），
         LLaMA 3（32-80 层），Mistral（32 层）
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # ===== 1. 词元嵌入 =====
        # 是什么：查找表：token ID → 稠密向量
        # 为什么：将整数（ID）转换为神经网络可以处理的连续向量。
        #      形状：[50257, 768] —— 词表中每个 token 一行
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # 是什么：应用于嵌入的 Dropout
        # 为什么：早期 Dropout 防止模型在训练时过拟合到
        #      特定的嵌入值
        self.embd_dropout = nn.Dropout(config.embd_dropout)

        # ===== 2. TRANSFORMER 块 =====
        # 是什么：N 个相同 Transformer 层的堆叠
        # 为什么：nn.ModuleList 注册每个块，使 PyTorch 能跟踪
        #      它们的参数用于训练。普通 Python 列表
        #      不会被跟踪！
        #
        #      每个块：RMSNorm → 注意力(+残差) → RMSNorm → FFN(+残差)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout
            )
            for _ in range(config.num_layers)
        ])

        # ===== 3. 最终归一化 =====
        # 是什么：输出头之前的最后一次 RMSNorm
        # 为什么：最后一个 Transformer 块的输出是原始的（未归一化的）。
        #      我们在投影到词表之前进行归一化，使
        #      语言模型头获得干净、缩放良好的输入。
        self.final_norm = RMSNorm(config.d_model)

        # ===== 4. 语言模型头（输出投影） =====
        # 是什么：线性投影：d_model → vocab_size
        # 为什么：将每个 token 的 768 维"理解"
        #      转换为 50257 维的分数向量——每个可能的
        #      下一个 token 一个分数。
        #
        #      logits[b, t, v] = "在 batch b 中位置 t 之后
        #                         token v 成为下一个词的分数"
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # ===== 5. 权重绑定（Weight Tying） =====
        # 是什么：在嵌入层和语言模型头之间共享权重矩阵
        # 为什么：嵌入将 token → 向量。语言模型头将
        #      向量 → token。这是互逆操作！
        #
        #      共享权重有三个好处：
        #      1. 参数效率：节省 50257×768 = 3860 万参数
        #         （GPT-2 small 总参数的 30%！）
        #      2. 更好的正则化：共享矩阵从两个方向获得
        #         梯度信号，提高 token 表示的质量
        #      3. 理论优雅：输入和输出 token
        #         存在于同一语义空间中
        #
        #      工作原理：将 self.lm_head.weight 指向
        #      与 self.token_embedding.weight 相同的张量，意味着
        #      PyTorch 对两者使用相同的内存。
        # 把文字变成数字的“入口字典”，和把数字变成文字的“出口字典”，其实是同一套数据！
        # 在 PyTorch 里，通过这短短一行代码，让入口和出口共享了同一块物理内存。
        # 这一下就帮模型省掉了几千万甚至几亿个参数的显存占用，简直是工程美学的典范！
        self.token_embedding.weight = self.lm_head.weight

        # ===== 6. 权重初始化 =====
        # 是什么：用 Normal(0, 0.02) 初始化所有权重
        # 为什么：从正确的分布开始至关重要。
        #      太小 → 梯度消失，模型永远学不会。
        #      太大 → 激活饱和，梯度爆炸。
        #      0.02 标准差使值大多在 [-0.04, 0.04] 之间，
        #      这是 Transformer 的最佳区间。
        self.apply(self._init_weights)
        print(f"GPT initialized with {self.get_num_params():,} parameters")

    def _init_weights(self, module: nn.Module):
        """使用 GPT-2 方案初始化权重。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        """统计总的可训练参数数量（权重 + 偏置）。"""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor = None
    ) -> tuple:
        """
        是什么：将一批 token 序列通过 GPT 模型处理。

        参数：
            input_ids: [batch_size, seq_len] —— 每个序列的 token ID
            targets:   [batch_size, seq_len] —— 相同的 token，用于计算损失
                       （模型从 input_ids[t] 预测 input_ids[t+1]）

        返回：
            logits: [batch, seq_len, vocab_size] —— 原始预测分数
            loss:   标量 —— 交叉熵（如果未提供 targets 则为 None）

        错位一位技巧：
            输入：  [The,  cat,  sat,  on,   the,  mat]
                     ↓     ↓     ↓     ↓     ↓     ↓
            目标：  [cat,  sat,  on,   the,  mat,  ?]
            预测：  P(cat|The) P(sat|The,cat) ... P(mat|The,cat,sat,on,the)

            我们截取 logits[:, :-1]（去掉最后一个）和 targets[:, 1:]（去掉第一个）
            来对齐预测与下一个词。
        """
        batch_size, seq_len = input_ids.shape

        # ===== 1. 嵌入 TOKEN =====
        # 输入：[batch, seq] token ID
        # 输出：[batch, seq, d_model] 连续向量
        x = self.token_embedding(input_ids)
        x = self.embd_dropout(x)

        # ===== 2. 创建因果掩码 =====
        # 是什么：下三角掩码：token i 只能看到 token 0..i
        # 为什么：没有这个，模型在预测下一个 token 时
        #      会"作弊"——偷看未来的 token。
        # 注意：create_causal_mask 定义在第 5 章（注意力）
        mask = create_causal_mask(seq_len, input_ids.device)

        # ===== 3. TRANSFORMER 层 =====
        # 是什么：依次通过所有 N 个 Transformer 块
        # 为什么：每一层都在精炼表示。浅层
        #      捕获语法。深层捕获语义。
        for layer in self.layers:
            x = layer(x, mask)

        # ===== 4. 最终归一化 =====
        x = self.final_norm(x)

        # ===== 5. 投影到词表 =====
        # 是什么：从 d_model 维的"理解"转换为 vocab_size 维的分数
        # 为什么：每个位置获得每个可能的下一个 token 的分数。
        #
        # 示例：logits[0, 3, 2603] = 9.2 意味着：
        #   "对于 batch 0，位置 3，token 2603（'mat'）的分数是 9.2"
        #   分数越高 = 模型认为这个 token 越可能。
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        # ===== 6. 计算损失（仅训练时） =====
        loss = None
        if targets is not None:
            # 是什么：使用错位一位对齐预测和目标
            #
            # logits[:, :-1, :]：位置 0..seq-2 的预测
            # targets[:, 1:]：位置 1..seq-1 的真实 token
            #
            #          位置：    0      1      2      3
            #          输入：    The    cat    sat    on
            #          目标：    cat    sat    on     the
            #          Logits： P(cat) P(sat) P(on)  P(the)
            #                                        ^
            #                                   我们丢弃这个
            #                                   （没有对应目标）
            logits_flat = logits[:, :-1, :].contiguous().view(
                -1, self.config.vocab_size
            )  # [batch*(seq-1), vocab_size]
            targets_flat = targets[:, 1:].contiguous().view(
                -1
            )  # [batch*(seq-1)]

            # 是什么：交叉熵损失
            # 为什么：对每个预测，计算 -log(P(正确token))。
            #      在 batch 中所有预测上取平均。
            #      损失越低 = 对正确预测越有信心。
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
    ) -> torch.Tensor:
        """
        是什么：逐 token 生成新文本（自回归）。
        为什么：在推理时，我们生成一个 token，追加它，
             然后生成下一个。每个 token 依赖于所有
             之前生成的 token。

        @torch.no_grad()：为什么这个装饰器至关重要：
            训练时，PyTorch 构建计算图
            跟踪每个操作——这使反向传播成为可能
            但消耗内存。
            推理时，我们不需要梯度。@torch.no_grad()
            禁用计算图，节省约 50% GPU 内存
            并使生成速度提升约 2 倍。

        采样参数：
            temperature：控制随机性。
                         < 1.0 = 集中/确定性
                         = 1.0 = 自然分布
                         > 1.0 = 创造性/狂野

            top_k：只从最可能的 K 个 token 中采样。
                   例如，top_k=50 意味着"只考虑前 50 个 token"

            top_p：核采样。保留累积概率 ≥ top_p 的最小 token 集合。
                   例如，top_p=0.9 意味着"保留 token 直到我们拥有
                   90% 的概率质量"
        """
        # 是什么：将模型切换到评估模式
        # 为什么：禁用 Dropout。训练时，Dropout 随机
        #      屏蔽神经元以进行正则化。生成时，
        #      我们希望所有神经元都活跃以获得一致的输出。
        self.eval()

        for _ in range(max_new_tokens):
            # ===== 如果太长则裁剪 =====
            # 是什么：如果序列超过 max_seq_len，只保留
            #       最近的 token
            # 为什么：模型有固定的最大上下文窗口。
            if input_ids.shape[1] > self.config.max_seq_len:
                input_ids = input_ids[:, -self.config.max_seq_len:]

            # ===== 前向传播 =====
            # 是什么：获取下一个 token 的预测
            # 为什么：logits[:, -1, :] 只取最后一个位置。
            #      我们只关心接下来是什么，而不是
            #      已经生成的过去位置。
            logits, _ = self.forward(input_ids)
            logits = logits[:, -1, :]  # [batch, vocab_size]

            # ===== 应用温度 =====
            logits = logits / temperature

            # ===== TOP-K 过滤 =====
            # 是什么：只保留 K 个最可能的 token，屏蔽其余的
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float('-inf')

            # ===== TOP-P（核）过滤 =====
            # 是什么：保留累积概率 > top_p 的最小 token 集合
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True
                )
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1
                )
                # 移除累积概率超过 top_p 的 token
                sorted_indices_to_remove = cumulative_probs > top_p
                # 右移：始终保留第一个 token
                sorted_indices_to_remove[:, 1:] = (
                    sorted_indices_to_remove[:, :-1].clone()
                )
                sorted_indices_to_remove[:, 0] = False
                # 散射回原始顺序
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')

            # ===== 采样下一个 TOKEN =====
            # 是什么：将 logits → 概率 → 选择一个 token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # ===== 追加到序列 =====
            input_ids = torch.cat([input_ids, next_token], dim=1)

        self.train()  # 恢复训练模式，以免影响后续训练中的 Dropout
        return input_ids
```

### 详细解释：

#### 第一部分：`__init__` —— 在车间里把车造出来

这里面有一个极其聪明的工业界省钱黑科技：**权重绑定（Weight Tying）**。

在代码的第 60 行：`self.token_embedding.weight = self.lm_head.weight`。

- 你还记得我们在讲解“出口大表（LM Head）”时说的吗？把文字变成数字的“入口字典”，和把数字变成文字的“出口字典”，其实是**同一套数据**！
- 在 PyTorch 里，通过这短短一行代码，让入口和出口共享了同一块物理内存。这一下就帮模型省掉了几千万甚至几亿个参数的显存占用，简直是工程美学的典范！

#### 第二部分：`forward` —— 在驾校里疯狂考试（训练）

这是模型在出厂前，日夜不停地做“填空题”的地方。这里最精妙的逻辑是“错位一位技巧”。

在第 132 行：为了让计算机一次性算完一整句话的交叉熵损失，代码把输入和答案做了一个错位。

- 输入（给模型看的题）：`[The, cat, sat, on, the]`
- 目标（用来扣分的答案）：`[cat, sat, on, the, mat]` 模型看着 `The` 预测 `cat`，看着 `The cat` 预测 `sat`…… 这一套极度丝滑的矩阵错位运算，让 GPU 的并行计算能力发挥到了极致。

#### 第三部分：`generate` —— 终于上路，和你聊天（推理采样）

当模型训练完成，我们就来到了最后一个函数。这里有一个巨大的转变：**模型不再算 Loss 了，它开始“掷骰子”说话了！**

为了让模型说话既符合逻辑，又充满惊喜（而不是变成一个只会背书的复读机），工程师在最后加了三个极其强大的“概率遥控器”：

1. **Temperature（温度）：** 调节“平庸”与“疯狂”。温度越低，模型越死板，只选概率最高的词；温度越高，原本概率极低的词也有机会蹦出来，模型变得天马行空。
2. **Top-K：** 粗暴的“末位淘汰”。不管后面跟了多少个可能的词，我只取前 K 个（比如前 50 个），剩下的彻底砍掉，防止模型突然发疯说胡话。
3. **Top-P（核采样）：** 聪明的“按资排辈”。从概率最高的词开始往小袋子里装，只要袋子里的概率总和达到了 P（比如 0.9），就立刻封口。剩下的词不管有多少，全部扔掉。



## nn.Parameter vs register_buffer vs 普通属性

这是一个常见的困惑。以下是权威指南：

| 类型 | 创建方式 | 被优化器跟踪？ | 保存在 state_dict 中？ | 被 .to(device) 移动？ |
|---|---|---|---|---|
| `nn.Parameter` | `nn.Parameter(tensor)` | 是 | 是 | 是 |
| `register_buffer` | `self.register_buffer("name", t)` | 否 | 是 | 是 |
| 普通属性 | `self.x = tensor` | 否 | 否 | 否 |

我们的模型使用：
- **nn.Parameter**：所有权重（nn.Linear、nn.Embedding 自动创建这些）
- **register_buffer**：RoPE 的 cos/sin 缓存（不可学习，但需要移动到 GPU）
- **普通属性**：config 对象（不是张量，不需要 GPU）

### 这是一个极其经典的 PyTorch 进阶知识点！很多初学者在写代码时，直接用 `self.x = tensor` 导致张量无法移动到显卡上，或者在保存模型时发现丢了数据，被折磨得死去活来。

这个表格非常完美，直接击中了 PyTorch 底层设计的核心。为了让你对这三个概念建立起**绝对清晰的物理直觉**，我们不讲代码，我们来打一个“宇宙飞船（`nn.Module`）”的比方：

### 想象一下，你正在建造一艘准备发射到太空（GPU）的飞船（大模型），飞船里装了三类完全不同的东西：

#### 1. `nn.Parameter`（参数）：飞船的“精密发动机”

- **物理直觉：** 这是飞船的核心部件。在飞行（训练）过程中，地面控制中心（Optimizer 优化器）需要时刻监控它的状态，并且**不断向它发送微调指令（梯度更新）**，让它运转得更好。
- **动作响应：**
  - 发射时（`.to(device)`）：必须带上太空（GPU）。
  - 微调时（`optimizer.step()`）：**跟进修改数值（可学习）。**
  - 保存图纸时（`state_dict`）：必须精确记录它的最后状态，否则飞船就废了。
- **GPT 中的例子：** `nn.Linear` 里的权重矩阵、`nn.Embedding` 里的词表矩阵。这些就是大模型那几百亿的“脑细胞”。

#### 2. `register_buffer`（缓冲区）：飞船的“星图导航仪”

- **物理直觉：** 这是你提前在地球上印好的一份精密星图（预计算数据）。在太空中，你需要时刻看着它来计算轨道（需要和发动机一起参与矩阵乘法），所以它**必须和你一起上太空**。但是！这份星图是客观真理（比如数学公式），无论你怎么飞，它都**绝对不能被修改**。
- **动作响应：**
  - 发射时（`.to(device)`）：必须带上太空（GPU）。
  - 微调时（`optimizer.step()`）：**绝对忽略它，不计算梯度（不可学习）。**
  - 保存图纸时（`state_dict`）：**必须一起打包带走！**（很多人会疑惑，既然不改变，为什么还要保存？因为如果别人下载了你的模型权重，由于没有执行你的初始化代码，他们会缺失这份星图，导致模型直接崩溃）。
- **GPT 中的例子：** 刚才那一章的 **RoPE 旋转位置编码的 cos 和 sin 缓存表**。它们只是用来给词汇打上位置烙印的数学常量，不需要被训练。

#### 3. 普通属性（`self.x`）：驾驶员的“咖啡杯”

- **物理直觉：** 比如你带上飞船的一杯咖啡，或者一张写着“目标火星”的便利贴。这东西只在控制舱里看看，**它不需要接入飞船的精密电力系统，也不需要承受太空的真空环境**。
- **动作响应：**
  - 发射时（`.to(device)`）：留在原地（CPU）。
  - 微调时（`optimizer.step()`）：完全无视。
  - 保存图纸时（`state_dict`）：不被记录进官方文件。
- **GPT 中的例子：** `GPTConfig` 配置对象（存着层数 `num_layers=12` 之类的整数），或者 `dropout` 的比例（一个浮点数 `0.1`）。

## Logits 实际长什么样

```python
# 前向传播后，logits 的形状为 [batch=1, seq=6, vocab=50257]：
logits[0, 5, :]  # 位置 5 的预测（预测第 6 个 token）
# = 一个包含 50257 个数字的数组，类似：
# [0.1, -0.3, 0.7, ..., 9.2, ..., -2.1]
#  ^^^^  ^^^^  ^^^^       ^^^^       ^^^^
#  "the" "a"   "an"       "mat"      "xyzzy"

# softmax 之后：概率之和为 1.0
probs = softmax(logits[0, 5, :])
# [0.0001, 0.0001, 0.0003, ..., 0.45, ..., 0.0000]
#                              ^^^^
#                          "mat" 有 45% 的概率

# 模型对位置 5 的 top-5 预测：
top5_indices = torch.topk(logits[0, 5, :], 5).indices
# → [2603, 4521, 1234, 8901, 345]  (token ID)
# → ["mat", "rug", "floor", "table", "chair"]
```

### 用物理直觉把这三步（Logits → Softmax → Top-K）彻底拆解开来：

#### 第一步：Logits —— “毫无顾忌的原始打分表”

```python
# logits[0, 5, :] = [0.1, -0.3, 0.7, ..., 9.2, ..., -2.1]
```

- **物理直觉：** 想象一场极其混乱的选秀节目。评委（也就是上一层的 LM Head 线性层）在给 50,257 个参赛选手（词汇）打分。
- 因为是纯粹的矩阵乘法和加法算出来的，所以这个打分**没有任何规则限制**。分数可以是负数（`-2.1` 表示极其讨厌），可以是小数（`0.1`），也可以是极高的高分（`9.2` 表示极其看好）。
- **痛点：** 计算机看着这一堆参差不齐、有正有负的数字，根本不知道该怎么用它来“掷骰子”（没法算概率）。

#### 第二步：Softmax —— “残酷的零和博弈放大器”

```python
# probs = softmax(logits[0, 5, :])
# [0.0001, 0.0001, 0.0003, ..., 0.45, ..., 0.0000]
```

这是整段代码里最核心的数学魔法。Softmax 绝对不仅仅是简单地把分数“变成百分比”那么简单，它是一个极其暴力的“马太效应放大器”。

在数学上，Softmax 的公式是：先给每个分数套上自然底数 e （即 e^{logit}），然后再求和算百分比。

- **为什么要套上 e ？**

  假设 "mat" 的 Logit 是 `9.2`，"rug" 的 Logit 是 `8.2`。从表面上看，两者只差了 `1.0` 分，感觉差距不大。

  但是一旦经过 e 的指数级放大：

  $e^{9.2}$ 约等于 9897

  $e^{8.2}$ 约等于 3640

  看到了吗？原本只有 `1.0` 的微小分差，瞬间被拉开成了近乎 **3 倍**的绝对碾压！

- **物理直觉：** Softmax 把一个“大家随便举牌子”的舞台，变成了一张“总和永远是 100% 的终极披萨”**。它会极其霸道地把那些微弱的负分和小数直接压碎成 `0.0000`（渣都不剩），然后把绝大部分的披萨面积（45%）强行塞给那个最高分（`9.2`）。这迫使模型在吐出文字时变得**极度果断。

#### 第三步：Top-k 与索引映射 —— “翻译盲盒”

```Python
# top5_indices = torch.topk(logits[0, 5, :], 5).indices
# → [2603, 4521, 1234, 8901, 345]  (token ID)
# → ["mat", "rug", "floor", "table", "chair"]
```

经历过残酷的 Softmax 后（实际上，像你代码里演示的那样，工程上为了性能，我们常常直接对 Logits 做 `topk` 排序，因为指数函数的单调性保证了：**Logit 分数最高的，对应的概率一定也是最大的**）。

计算机终于拿到了它最想要的：**一组按可能性从大到小排好序的数字 ID。**

最后这一步，其实就是我们在学 Embedding 时第一堂课的内容：**查字典**。

它拿着 `2603` 这个 ID，跑到那个尺寸为 `50257` 的词表文件（Tokenizer 字典）里一查，发现这个 ID 对应的字符串是 `"mat"`。

于是，大模型在屏幕上“哒”的一声，打出了一个 `"mat"`。

至此，一段包含了几百亿次浮点运算的 Transformer 之旅，在一瞬间完成了闭环。

---

**上一章：** [第 6 章 —— Transformer 块](06_transformer_block_zh.md)
**下一章：** [第 8 章 —— 训练流程](08_training_zh.md)

---
