# 第 2 章 —— 分词（Tokenization）：把文字变成数字

## 给 5 岁小孩的类比

计算机只能理解**数字**。它不知道字母"A"是什么意思——它只认识"65"（ASCII 码）。所以我们需要在把文本喂给神经网络之前，先把它转换成数字。

最简单的想法：**给每个词分配一个数字**：
```
"cat"  ->  9246
"sat"  ->  6734
"on"   ->   389
"the"  ->   279
"mat"  -> 16789
```

但英语有几十万个单词。我们真的需要给"antidisestablishmentarianism"分配一个编号吗？而且那些在我们建词表时还不存在的新词（比如"skibidi"）怎么办？

## 解决方案：子词分词（BPE）

我们不按整词切分，而是把文本拆成**高频子词片段**：

```
"unbelievable" -> "un" + "believ" + "able"
"running"      -> "runn" + "ing"
"cats"         -> "cat" + "s"
"lower"        -> "low" + "er"
"GPT"          -> "G" + "P" + "T"
```

这就是**字节对编码（Byte Pair Encoding，BPE）**——GPT-2、GPT-3、GPT-4 以及大多数现代模型使用的算法。

### 什么是 BPE (Byte Pair Encoding) 分词？

BPE 的中文叫“字节对编码”。你可以把它理解为“智能拼乐高”。

在 BPE 出现之前，AI 科学家切分句子只有两种极端的笨办法：

- **按单词切**（Word-level）：比如把 "I love playing basketball" 切成 4 个词。
  - *缺点*：人类的词汇太多了（尤其是加上打字错误、新造的网络词），AI 的词典根本装不下。如果遇到不认识的词（比如 "basketballs"），系统就傻眼了。
- **按字母切**（Character-level）：把句子切成 "I", " ", "l", "o", "v", "e"...
  - *缺点*：字母本身没有意义。而且如果按字母切，一句话会被切得无限长，AI 处理起来会非常非常慢，记住了后面就忘了前面。

**BPE 找到了一个完美的中间态——“子词（Subword）切分”。**

**BPE 的工作原理（乐高法则）：**

1. **打散成零件**：一开始，BPE 把所有语料都打散成最基础的单字母（或者字节）。
2. **寻找好搭档**：它开始统计，哪两个零件最经常挨在一起？它发现 `e` 和 `r` 经常一起出现。
3. **把搭档焊死**：BPE 就把 `e` 和 `r` 焊死，变成一个新的乐高积木块 `er`，加进词典里。
4. **继续找搭档**：接着它发现 `play` 和 `ing` 经常组合，于是把它们也组合成一个新积木块。

经过成千上万次的循环合并，BPE 整理出了一套**最常用的积木块（Token）字典**。 比如 "unbelievable" 这个词，BPE 可能不会把它当成一个完整的词，也不会拆成十几个单字母，而是拆成它认识的积木块：`un` + `believ` + `able`。

**BPE 的核心优势：** 既能用有限的词典（通常是几万到十几万个 Token）组合出宇宙中所有的词，又能保留单词的前缀、后缀等含义。

------

### BPE 如何工作——逐步演示

BPE 从每个字符作为独立"词元（Token）"开始，然后反复合并最频繁出现的字符对：

**起始文本：** `"low lower lowest"`

```
第 0 步（初始——每个字符是一个词元）：
l o w _ l o w e r _ l o w e s t

第 1 步（最频繁的对：'l'+'o' -> 'lo'）：
lo w _ lo w e r _ lo w e s t

第 2 步（最频繁的对：'lo'+'w' -> 'low'）：
low _ low e r _ low e s t

第 3 步（最频繁的对：'e'+'s' -> 'es'）：
low _ low e r _ low es t

第 4 步（最频繁的对：'es'+'t' -> 'est'）：
low _ low e r _ low est

第 5 步（最频繁的对：'low'+'_' -> 'low_'）：
low_ low e r _ low_ est
```

### 模拟BPE分词器：

```python
import re
from collections import Counter

def get_vocab(corpus):
    """初始化：将语料按字符拆分，每个单词末尾添加 </w>，字符之间加空格表示初始词元序列。"""
    # 先将空格替换为 </w> 空格，以便保留单词边界
    corpus = corpus.replace(" ", " </w> ")
    # 按空白字符分割得到每个单词（包括 </w> 作为单独 token）
    words = corpus.split()
    vocab = {}
    for word in words:
        # 在字符序列末尾手动添加 </w> 如果还没有的话，这里已经包含了
        # 但为了统一，我们给每个单词（非 </w>）的字符序列末尾加 </w>
        if word != "</w>":
            chars = " ".join(list(word)) + " </w>"
        else:
            continue   # 跳过单独的 </w>，因为它不应该单独出现
        vocab[chars] = vocab.get(chars, 0) + 1
    return vocab

def get_stats(vocab):
    """统计所有相邻词元对的频率"""
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols)-1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    """将指定词元对合并为一个新词元，更新词汇表"""
    bigram = re.escape(' '.join(pair))
    replacement = ''.join(pair)
    new_vocab = {}
    for word, freq in vocab.items():
        # 替换所有该相邻对为合并后的单个词元
        new_word = re.sub(bigram, replacement, word)
        new_vocab[new_word] = freq
    return new_vocab

def bpe(corpus, num_merges):
    """执行 BPE 算法，返回经历 num_merges 次合并后的词表，以及每次合并的详情。"""
    vocab = get_vocab(corpus)
    print(f"初始词表（单词及其频率）：{vocab}")
    print(f"原始文本：'{corpus}'")
    print("\n初始序列：", list(vocab.keys()))
    
    merges = []
    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        most_frequent = max(pairs, key=pairs.get)
        print(f"\n第 {i+1} 步：最频繁对 {most_frequent} (频率 {pairs[most_frequent]}) -> 合并为 '{''.join(most_frequent)}'")
        vocab = merge_vocab(most_frequent, vocab)
        merges.append(most_frequent)
        print(f"当前词表序列：{list(vocab.keys())}")
    return vocab, merges

# 示例：模拟你提供的例子
corpus = "low lower lowest"
num_merges = 5   # 执行5次合并，如示例所示
final_vocab, merges = bpe(corpus, num_merges)
print("\n最终词表：", set(''.join(m) for m in merges) | set(''.join(k.split()) for k in final_vocab.keys()))
```

经过足够多的合并后，我们得到一个词汇表：`{l, o, w, e, r, s, t, _, lo, ow, low, er, es, est, low_}`

注意上面的逻辑，每一步只会合并出一个新词元！

现在，即使是从未见过的新词也可以用这些片段来表示：

```
"lowest"  -> "low" + "est"     （两个都在词汇表里！）
"slower"  -> "s" + "low" + "er" （从没见过，但能处理！）
```

注意：拆分词的时候会在末尾加一个特殊结束符，如 `</w>`，上面的例子就是_（空格）

注意这里的下划线_是空格的意思，是指一个单词的结束；而下面的EOS序列结束词元，是指一个文档的结束。

### 为什么 BPE 比词级分词更好

| 问题 | 词级分词 | BPE |
|---|---|---|
| "running" vs "run" | 不同的词元——没有共享含义 | "runn" + "ing"——模型能看到联系 |
| 新词："rizz" | 未知词元 → 模型失败 | "r" + "i" + "z" + "z" → 用字符级兜底 |
| 词汇表大小 | 50 万+（太多罕见词） | 5 万（平衡、高效） |
| Unicode/emoji 处理 | 经常出错 | 字节级兜底永远不会失败 |

### 特殊字符和 emoji 怎么办？

BPE 操作的是**字节**，不是字符。这意味着它可以分词任何能表示为字节的东西——emoji、中文字符、代码、LaTeX，甚至二进制数据：

```
"Hello 😊"  ->  ["Hello", " Ġ", "😊"]    （Ġ = GPT 分词器中的空格前缀）
"你好"       ->  通过 UTF-8 字节进行分词
"def foo():"->  ["def", "Ġfoo", "()", ":"]
```

### 中文分词示例：GPT-2 是怎么切"你好"的？

GPT-2 的 BPE 是用**英文为主的语料**训练的，所以对中文非常不友好——每个常见汉字通常会被拆成 **2～3 个字节级词元**。

**"你好" 在 UTF-8 下是 6 个字节：**

```
"你"  ->  0xE4 0xBD 0xA0   (3 bytes)
"好"  ->  0xE5 0xA5 0xBD   (3 bytes)
```

用 `tiktoken.get_encoding("gpt2").encode("你好")` 实际输出：

```python
>>> enc = tiktoken.get_encoding("gpt2")
>>> enc.encode("你好")
[19526, 254, 25001, 121]   # 2 个汉字 -> 4 个 token！

>>> enc.encode("人工智能")
[21689, 32432, 98, 162, 247, 118, 47797, 121]   # 4 个汉字 -> 8 个 token！
```

**对比 GPT-4 的 cl100k_base tokenizer（对中文友好得多）：**

```python
>>> enc4 = tiktoken.get_encoding("cl100k_base")
>>> enc4.encode("你好")
[57668, 53901]             # 2 个汉字 -> 2 个 token（每字一个！）

>>> enc4.encode("Hello world")
[9906, 1917]               # 对比：英文也是 2 个 token
```

**这就是为什么用 GPT-2 / GPT-3 处理中文又慢又贵：**

| 文本               | 字符数 | GPT-2 token 数 | GPT-4 token 数 | 差距     |
| ------------------ | ------ | -------------- | -------------- | -------- |
| "Hello world"      | 11     | 2              | 2              | 相同     |
| "你好"             | 2      | 4              | 2              | 2×       |
| "你好，世界"       | 5      | 11             | 6              | ~2×      |
| "人工智能"         | 4      | 8              | 5              | ~1.6×    |

**现代中文模型的做法：** Qwen、ChatGLM、DeepSeek、Baichuan 等**中文优先**的模型都训练了**专用 tokenizer**，把常见汉字（"的"、"是"、"我"、"了"）直接合并成**单个 token**，甚至把常见词组（"因为"、"所以"、"人工智能"）也合并成 1 个 token。这让同样一段中文，在 Qwen 上的 token 数只有 GPT-2 的 **1/3 到 1/5**，训练和推理都快得多。

> 💡 **小实验：** 去 [tiktokenizer.vercel.app](https://tiktokenizer.vercel.app) 把同一段中文分别用 `gpt2`、`cl100k_base`（GPT-4）切一下，亲眼看看 token 数的差距。

### GPT 分词器的约定

| 词元 | 示例 | 含义 |
|---|---|---|
| 普通词元 | `"cat"`、`"the"`、`"ing"` | 常规子词片段 |
| 空格前缀 | `"Ġcat"`、`"Ġthe"` | 词在空格之后开始（Ġ 是特殊字符） |
| `<\|endoftext\|>` | EOS 词元 | 标记文档结束——对训练至关重要 |
| 大写字母 | `"The"` vs `"the"` | 不同的词元！大小写有区别 |

### EOS 词元——为什么它很重要

`<|endoftext|>`（序列结束，文档结束）词元**至关重要**，却经常被忽视：

```python
# 没有 EOS——两个文档被合并了：
doc1 = "The cat sat."     # 词元：[464, 3797, 3332, 13]
doc2 = "The dog ran."     # 词元：[464, 3290, 3407, 13]
# 结果：[464, 3797, 3332, 13, 464, 3290, 3407, 13]
# 模型看到的是："...sat. The dog ran."——以为是一个文档
# 学到的是："sat." 后面经常跟 "The"——错误！

# 有 EOS——文档被正确分隔：
tokens = [464, 3797, 3332, 13, EOS, 464, 3290, 3407, 13, EOS]
# 模型学到的是：EOS 意味着"这里结束了，下一个词元与前面无关"
```

### 单词结束和文档结束的直观对比

| 符号            | 干什么的 | 例子                                                      |
| --------------- | -------- | :-------------------------------------------------------- |
| `_` / `</w>`    | 分割单词 | `cat_` 和 `dog_` 是两个词                                 |
| `<|endoftext|>` | 分割文档 | `……sat.<|endoftext|>The dog……` 告知模型这是两篇独立的文章 |

## 分词器代码——逐行注释

```python
from dataclasses import dataclass
import tiktoken


@dataclass
class TokenizerConfig:
    """
    功能：把所有分词器设置集中在一个地方。
    原因：就像一张配方卡——在整个项目中保持一致。
         改一个值，所有地方自动更新。
    """
    name: str = "gpt2"                # 功能：使用 GPT-2 的预训练 BPE 分词器
                                       # 原因：和 GPT-3/4 相同的 BPE——50K 次合并，
                                       #      在数十亿文档上经过实战检验，
                                       #      而且已经训练好了（不用花几周时间）
    vocab_size: int = 50257           # 功能：唯一词元的总数
                                       # 原因：50,257 是 GPT-2 词汇表的确切大小
                                       #      （50,000 次合并 + 256 个字节词元 + 1 个 EOS）
                                       #      这是"恰到好处"的数字——
                                       #      大到能覆盖罕见子词，
                                       #      小到能保证矩阵运算高效


class SimpleTokenizer:
    """
    功能：封装 tiktoken，提供友好、一致的接口。
    原因：tiktoken 的原始 API 比较底层（每次调用都要指定
         allowed_special）。这个封装让 encode/decode
         变得简单——只需调用 .encode("hello") 就能拿到词元。
         
         它还统一处理 EOS 词元，确保我们在准备训练数据时
         永远不会忘记添加它。
    """

    def __init__(self, config: TokenizerConfig = None):
        """
        功能：用 GPT-2 的 BPE 词汇表初始化分词器。
        原因：我们使用预训练分词器，因为：
             1. 从零训练分词器需要数周的 CPU 时间
             2. GPT-2 的分词器是开源的、快速的、经过充分测试的
             3. 使用和生产模型相同的分词器意味着我们的代码
                和 GPT-3 的分词方式完全一致
        """
        self.config = config or TokenizerConfig()

        # 功能：从 tiktoken 加载 GPT-2 编码
        # 原因：tiktoken 存储了预训练的 BPE 合并表。
        #      get_encoding("gpt2") 加载 GPT-2 训练时使用的
        #      那 50K 次合并。
        self.enc = tiktoken.get_encoding(self.config.name)

        # 功能：定义并编码序列结束词元
        # 原因：<|endoftext|> 是标记文档边界的特殊词元。
        #      训练时，我们在每个文档之间插入它，
        #      让模型学会一段文本在哪里结束、另一段在哪里开始。
        self.eos_token = "<|endoftext|>"       # 字符串表示
        self.eos_token_id = self.enc.encode(    # 转换为词元 ID
            self.eos_token,
            allowed_special={self.eos_token}    # 原因：tiktoken 默认出于安全考虑
                                                #      会阻止特殊词元。我们必须
                                                #      显式允许 EOS 编码。
        )[0]  # [0] 因为 encode() 返回列表——我们只要那个单独的 ID

    def encode(self, text: str) -> list[int]:
        """
        功能：把文本转换为整数词元 ID 列表。
        原因：神经网络只吃数字。像 "Hello world" 这样的
             原始字符串对矩阵乘法毫无意义。

        示例："Hello world" -> [15496, 995]

        底层原理：tiktoken 用预训练的 BPE 合并表把文本
        拆分成子词片段，然后在词汇表中查找每个片段的 ID。
        """
        # 功能：使用 tiktoken 基于 C/Rust 的快速编码器
        # 原因：tiktoken 是用 Rust 写的，不是 Python。
        #      它每秒可以分词数百 MB 的文本。
        #      纯 Python 的 BPE 分词器会慢 100 倍。
        return self.enc.encode(text, allowed_special={self.eos_token})

    def decode(self, ids: list[int]) -> str:
        """
        功能：把词元 ID 转换回人类可读的文本。
        原因：模型在推理时生成一串词元 ID 后，
             我们需要把它们转回文本，让人类能读懂输出。

        示例：[15496, 995] -> "Hello world"
        """
        return self.enc.decode(ids)

    @property
    def vocab_size(self) -> int:
        """
        功能：词汇表中有多少个唯一词元。
        原因：这个数字决定了模型输出层的大小——
             最后的 Linear 层必须有 vocab_size 个输出
             （每个可能的下一个词元对应一个分数）。
             
             50,257 意味着模型每次预测下一个词时
             要从 50,257 个选项中做选择。
        """
        return self.config.vocab_size


# ===== 功能：快速自测 =====
# 原因：在组合之前，先单独测试每个组件。
#      "分词器能用吗？"是一个 5 秒钟的检查，
#      能省下调试训练循环时几小时的痛苦。
if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    # 测试 1：基本文本
    test_text = "The cat sat on the mat."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"测试 1 — 基本文本：")
    print(f"  原文:   '{test_text}'")
    print(f"  编码:   {encoded}")
    print(f"  解码:   '{decoded}'")
    print(f"  匹配:   {test_text == decoded}")

    # 测试 2：EOS 词元
    eos = tokenizer.encode(tokenizer.eos_token)
    print(f"\n测试 2 — EOS 词元：")
    print(f"  字符串: '{tokenizer.eos_token}'")
    print(f"  词元 ID: {tokenizer.eos_token_id}")
    print(f"  编码结果: {eos}")

    # 测试 3：罕见/未见过的词
    rare = tokenizer.encode("antidisestablishmentarianism")
    decoded_rare = tokenizer.decode(rare)
    print(f"\n测试 3 — 罕见词：")
    print(f"  编码:   {rare}")
    print(f"  片段:   {[tokenizer.decode([t]) for t in rare]}")
    print(f"  解码:   '{decoded_rare}'")

    # 测试 4：Emoji/Unicode
    emoji = tokenizer.encode("Hello 😊 world")
    print(f"\n测试 4 — Emoji：")
    print(f"  编码:   {emoji}")
    print(f"  解码:   '{tokenizer.decode(emoji)}'")

    print(f"\n  词汇表大小: {tokenizer.vocab_size:,}")
```

**预期输出：**
```
测试 1 — 基本文本：
  原文:   'The cat sat on the mat.'
  编码:   [464, 3797, 3332, 319, 262, 2603, 13]
  解码:   'The cat sat on the mat.'
  匹配:   True

测试 2 — EOS 词元：
  字符串: '<|endoftext|>'
  词元 ID: 50256
  编码结果: [50256]

测试 3 — 罕见词：
  编码:   [378, 420, 1634, 2013, 82, 622, 441, 979, 389]
  片段:   ['ant', 'idis', 'establish', 'ment', 'ar', 'ian', 'ism']
  解码:   'antidisestablishmentarianism'

测试 4 — Emoji：
  编码:   [15496, 52430, 23530, 248, 995]
  解码:   'Hello 😊 world'

  词汇表大小: 50,257
```

## 困惑的50257的详细解释：

### 1.为什么是 256 个字节词元（Byte Tokens）？它是怎么推出来的？

这是 GPT-2 最伟大的创新之一。它的核心思想是：**与其教 AI 认“字母”，不如教 AI 认“字节（Byte）”。**

- **数学推导：** 在计算机科学中，最基础的数据单位是“字节（Byte）”。1 个字节由 8 个“比特（Bit，即 0 或 1）”组成。
- 根据排列组合，8 个 0 和 1 可以组合出 $2^8 = 256$ 种不同的状态（从 `00000000` 到 `11111111`）。
- **这就意味着，无论是什么文字体系**（英文、中文汉字、日文、甚至是颜文字 😭 和极其生僻的符号），在计算机底层，**最终全都是由这 256 个基础字节拼出来的**。

**为什么要用这 256 个字节做“基础词汇表”？**

在 GPT-2 之前，模型经常会遇到“不认识的词（Out-Of-Vocabulary）”。比如遇到一个极罕见的名字，模型就会输出一个代表未知的 `<UNK>` 符号，这会导致信息丢失。

GPT-2 把这 256 个字节作为基础打底，就相当于拥有了“数字世界的化学元素周期表”。哪怕遇到一个宇宙里从来没出现过的外星火星文组合，大不了 GPT-2 就不把它当成一个词，而是把它退化拆解成这 256 个基础字节的组合。**这样一来，GPT-2 的字典里永远不会有“不认识的词”！**

### 2. 50,000 次合并，到底在合并什么？

刚才说了，256 个字节是“原子”。但是如果让 AI 每次只读一个原子，效率太低了（比如一个中文汉字通常需要 3 个字节，按字节读，AI 会觉得句子无比漫长）。

所以，AI 需要把“原子”拼成“分子”甚至“大分子”。这就是这 50,000 次合并在做的事情。还记得上一课的“乐高拼搭法则”吗？

- **第 1 次合并：** 算法扫描了几十亿网页，发现字节 `t` 和字节 `h` 挨在一起的频率全宇宙最高。于是，“啪！” 把它们合并，创造了一个新词元 `th`。此时词汇表大小变成了 256 + 1 = 257。
- **第 2 次合并：** 算法继续扫描，发现 `th` 和 `e` 经常挨在一起。合并！创造了新词元 `the`。词汇表变成了 258。
- **第 N 次合并：** 发现 `a` 和 `p` 经常在一起组成 `ap`；然后 `ap` 又和 `ple` 组成 `apple`。
- **……一直重复这个动作，精准地执行 50,000 次。**

这 50,000 次合并出来的东西五花八门：

- 有常见的**单词**：` The`, `ing`, ` Apple`
- 有常见的**词根词缀**：`un`, `tion`, `est`
- 有常见的**标点组合**：`...`, `!?`
- 甚至有常见的**代码片段**：`    ` (四个空格缩进)

**为什么刚好是 50,000 次？**

注释里写了，这是个“恰到好处”的工程学数字。如果合并 10 万次，词汇表太大，AI 算力吃不消（矩阵太庞大）；如果只合并 1 万次，切出来的词太碎，一句话会被切成太长的一串，AI 记不住上下文。50,000 是一次次实验测出来的“甜点（Sweet Spot）”。

在 BPE 算法中，**“1 次合并”永远且必定会诞生“1 个新的积木块（新词元）”**。所以50000次合并，正好生成50000个新词元。

### 综上，50000+256+1=50257

---

## 动手练习：用 tiktoken 探索分词

试试用以下代码编码你自己的文本，观察不同语言和内容的 token 数差异：

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")  # GPT-4 使用的编码

# 试试编码你的名字
name = "你的名字"
tokens = enc.encode(name)
print(f"'{name}' → {len(tokens)} 个 token: {tokens}")

# 对比中英文
sentences = [
    "人工智能正在改变世界",
    "Artificial intelligence is changing the world",
    "def hello(): print('world')",  # 代码
    "🎉🎊🎈",                        # emoji
]

for s in sentences:
    t = enc.encode(s)
    print(f"[{len(t):>2} tokens] {s}")
    # 查看每个 token 对应的文本片段：
    print(f"           → {[enc.decode([tok]) for tok in t]}")
    print()
```

你会发现：中文每个字通常需要 1-2 个 token，英文常见词通常是 1 个 token，emoji 通常需要多个 token（因为 UTF-8 编码较长）。

---

**上一章：** [第 1 章 —— 环境搭建](01_setup_zh.md)
**下一章：** [第 3 章 —— 嵌入](03_embeddings_zh.md)
