# 第 10 章 —— 完整脚本（main_zh.py）

完整的可运行训练脚本位于仓库根目录的 `main_zh.py` 中。

它将所有内容内联在一起——分词器、模型、训练循环和推理——这样你只需克隆仓库并用一条命令运行。

```bash
python main_zh.py
```

## 脚本结构概览

```
main_zh.py
├── GPTConfig          # 模型配置（d_model, num_layers, ...）
├── RMSNorm            # 第 6 章
├── RotaryPositionalEmbedding  # 第 4 章
├── MultiHeadAttention # 第 5 章
├── SwiGLU             # 第 6 章
├── TransformerBlock   # 第 6 章
├── GPT                # 第 7 章（含 generate 方法）
├── TextDataset        # 第 8 章
├── CosineWarmupScheduler  # 第 8 章
├── train()            # 训练主循环
└── if __name__ == "__main__":
    ├── 加载数据（WikiText）
    ├── 创建模型
    ├── 训练
    ├── 绘制损失曲线
    └── 生成示例文本
```

## 两种配置

脚本中包含两种预设配置：

| 配置 | d_model | 层数 | 注意力头 | 参数量 | 适用硬件 |
|---|---|---|---|---|---|
| **迷你版**（默认） | 256 | 4 | 4 | ~15M | CPU / 任意 GPU |
| **GPT-2 small** | 768 | 12 | 12 | ~151M | 8GB+ GPU |

迷你版默认在 5,000 篇维基百科文章上训练 500 步。在 CPU 上大约需要 2-5 分钟，在 GPU 上只需几秒钟。

## 预期输出

```
正在加载数据...
已加载 5,000 篇文章，共 2,847,392 个 token
模型参数量: 15,234,561

Step      1/500 | Loss: 10.8547 | LR: 6.00e-05 | Toks/sec: 12,345
Step    100/500 | Loss: 6.2341  | LR: 3.00e-04 | Toks/sec: 45,678
Step    200/500 | Loss: 5.4123  | LR: 2.85e-04 | Toks/sec: 46,012
Step    300/500 | Loss: 4.9876  | LR: 2.41e-04 | Toks/sec: 45,890
Step    400/500 | Loss: 4.6543  | LR: 1.76e-04 | Toks/sec: 46,100
Step    500/500 | Loss: 4.3210  | LR: 1.00e-04 | Toks/sec: 45,950

训练完成！保存检查点到 checkpoints/model.pt
损失曲线已保存到 loss_curve.png

--- 生成示例 ---
提示词: "The"
生成: "The first of the two main groups of the ..."
```

> 注意：具体数值会因硬件和随机种子而异。关键是 Loss 应该持续下降。

## 常见问题排查

| 问题 | 原因 | 解决方案 |
|---|---|---|
| `CUDA out of memory` | 显存不足 | 减小 `batch_size` 或 `max_seq_len`，或增大 `grad_accum_steps` |
| Loss 不下降 | 学习率太大/太小 | 检查 `learning_rate`，典型值 3e-4 |
| Loss 突然变成 NaN | 梯度爆炸 | 确保 `grad_clip=1.0`，降低学习率 |
| 生成重复文本 | 训练不足或采样参数 | 训练更多步，或增大 temperature/top_p |
| 导入错误 | 缺少依赖 | 运行 `pip install torch tiktoken datasets numpy matplotlib` |

## 如何修改配置适配你的硬件

```python
# 如果你只有 CPU 或很小的 GPU（4GB）：
config = GPTConfig(
    d_model=128, num_layers=2, num_heads=4,
    max_seq_len=128, batch_size=4
)

# 如果你有 8GB GPU（RTX 3060/4060）：
config = GPTConfig(
    d_model=768, num_layers=12, num_heads=12,
    max_seq_len=256, batch_size=8, grad_accum_steps=4
)

# 如果你有 24GB GPU（RTX 3090/4090）：
config = GPTConfig(
    d_model=768, num_layers=12, num_heads=12,
    max_seq_len=512, batch_size=32
)
```

**经验法则：** 如果遇到 OOM（显存不足），优先减小 `batch_size`，然后减小 `max_seq_len`。用 `grad_accum_steps` 补偿小 batch 带来的梯度噪声。

训练完成后，脚本会将检查点保存到 `checkpoints/model.pt`，绘制损失曲线，并从几个提示词生成示例文本。

---

**上一章：** [第 9 章 —— 推理](09_inference_zh.md)
**下一章：** [第 11 章 —— 术语表](11_glossary_zh.md)

---
