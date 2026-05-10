# 第三次作业：基于 LSTM 与 Transformer 的古诗生成

窦博涵 SA25219029 微电子学院

## 1. 作业目标

本次作业的目标是使用 PyTorch 实现一个能够生成古诗的语言模型，并对比 `LSTM` 与 `Transformer` 两种模型在诗词生成任务上的表现。 

最终实现了一个能够根据指定开头词和指定格式生成诗句的系统，并完成了模型训练、测试与结果分析。

---

## 2. 数据集与预处理

### 2.1 数据来源与处理

数据来自 `chinese-poetry` 项目中的唐诗和宋诗数据。原始数据为繁体字、包含不同体裁的混合文本，在训练前对数据进行了额外的清洗。最终将原始诗词 JSON 文件中的繁体中文统一转换为简体中文，并输出到 `data/simple/` 目录下，便于后续统一训练。

### 2.2 诗词格式分类

混合训练时发现模型效果较差，为了降低模型训练难度，将五言/七言的律诗/绝句分开训练。

对于不满足这些条件的样本，直接过滤掉。

### 2.3 数据组织方式

在实验初期，我尝试过使用滑窗方式构造训练样本，希望更充分利用数据。但实际效果很差。后续分析认为原因是滑窗会截断序列开头，导致模型无法稳定看到格式控制标记。后来改为每首完整的诗作为一条训练样本。

这样一条样本的 token 序列组织为：

```text
<BOS> <JUEJU/LUSHI> <LEN5/LEN7> 正文字符... <EOS>
```

例如一首五言绝句会构造成：

```text
<BOS> <JUEJU> <LEN5> 春 眠 不 觉 晓 ， 处 处 闻 啼 鸟 。 夜 来 风 雨 声 ， 花 落 知 多 少 。 <EOS>
```

训练时：

- 输入 `x = ids[:-1]`
- 标签 `y = ids[1:]`

### 2.4 数据统计

在当前实验设置下，控制条件为：

- 允许句长：五言、七言
- 允许体裁：绝句、律诗

统计结果如下：

- 词表大小：`12308`
- 过滤后保留诗词数：`136717`
- 过滤掉的诗词数：`175505`

这些样本再按 `8:2` 划分为训练集和测试集。

---

## 3. 模型设计

### 3.1 LSTM 模型

本项目中的 `LSTM` 模型由以下几个部分组成：

- `Embedding(vocab_size, embed_dim)`
- `Residual Projection: Linear(embed_dim, hidden_dim)`
- `LSTM(embed_dim -> hidden_dim, num_layers)`
- `Dropout`
- `Residual Add`
- `Linear(hidden_dim, vocab_size)`

其中残差支路用于将 embedding 投影到隐藏层维度，并与 LSTM 输出相加，以增强梯度传播能力，提高训练稳定性。前向过程如下：

```python
residual = self.residual_proj(x)
output, _ = self.lstm(x)
output = self.dropout(output)
output = output + residual
logits = self.fc(output)
```

### 3.2 Transformer 模型

本项目中的 `Transformer` 模型由以下几个部分组成：

- `Embedding(vocab_size, embed_dim)`
- `Positional Encoding`
- `TransformerEncoder`
- `Dropout`
- `Linear(embed_dim, vocab_size)`

由于生成任务要求当前位置只能看到前文，因此在 `TransformerEncoder` 中加入了 causal mask，使其具备自回归语言模型能力。

### 3.3 关键参数对比

在实验中，`LSTM` 和 `Transformer` 都分别设置了 `small`、`medium`、`large` 三种规模。关键参数配置如下表所示。

| Model | Scale | Embed Dim | Hidden Dim | Num Layers | Num Heads | FF Dim | Dropout |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | Small | 128 | 256 | 2 | - | - | 0.30 |
| LSTM | Medium | 256 | 512 | 2 | - | - | 0.25 |
| LSTM | Large | 256 | 768 | 3 | - | - | 0.20 |
| Transformer | Small | 128 | 256 | 2 | 4 | 512 | 0.20 |
| Transformer | Medium | 256 | 256 | 4 | 8 | 1024 | 0.20 |
| Transformer | Large | 512 | 256 | 6 | 8 | 2048 | 0.10 |

### 3.4 损失函数

训练时统一使用：

```python
nn.CrossEntropyLoss(ignore_index=pad_id)
```

---

## 4. 训练设置

### 4.1 训练脚本

训练主程序为`main.py`，测试脚本为`test.py`

### 4.2 优化器与学习率策略

为了让训练更快，同时得到最优效果，采用了`AdamW`，warmup，cosine learning rate decay，early stopping，自动保存最优 checkpoint等方法。

### 4.3 训练设备

实验在 `24GB` 显存的 `RTX 4090` 上进行。

### 4.4 训练策略

首先在混合数据上训练了LSTM模型，得到了比较好的效果。但是使用相同配置训练类似参数量的transformer模型时，发现模型效果差，难以收敛。且生成结果容易出现重复的现象。于是后续对transformer模型的训练改为仅训练五言律诗。

---

## 5. 生成策略

最开始生成时直接使用 `argmax`，但发现 Transformer 容易出现严重重复，例如：

- “处处处处处处”
- “山色山色山色”

因此后续改为：

- `temperature`配合`top-k` 采样

---

## 6. 实验结果

![loss_curve](outputs/combined_loss_curves.png)


从实验现象来看：

- `train loss` 会持续下降；
- `test loss` 在前若干轮下降明显；
- 后续 `test loss` 基本趋于稳定，甚至略有回升。这说明模型在后期开始过拟合训练集。

### 6.1 LSTM 结果

LSTM 的整体表现相对稳定，生成出的诗句更连贯，也更容易保持古诗的局部节奏。

测试示例：

```text
===== lstm_small =====
[5言/8句]
明月明河曲，西风入汉宫。
一朝同野鹤，一雨到林泉。
天道人相失，江淮水自空。
平生怀古意，相对若相逢。

===== lstm_medium =====
[5言/8句]
明月照山林，一身兼一心。
云烟生远岫，风雨过清林。
野渡多鱼乐，村童半竹阴。
幽居在天外，终日在山林。

===== lstm_large =====
[5言/8句]
明月三千里，秋光入楚氛。
孤山云不到，千古木争群。
草色寒生岸，梅香雾满云。
谁能一樽酒，聊共此时醺。
```

可以看出，LSTM 在本任务上生成质量较好，格式相对稳定，重复问题也较少。

### 6.2 Transformer 结果

Transformer 在训练 loss 上能够下降，但生成质量整体不如 LSTM 稳定。  
在初期实验中，Transformer 更容易出现：

- 词语重复
- 句式循环
- 后半段语义崩坏

在加入 `temperature + top-k` 采样后，结果有所改善。  
例如：

```text
===== transformer_medium =====
[5言/8句]
明月有佳色，孤舟无限情。
风光随月影，江影逐云声。
远岸风微散，残阳日易生。
何须知此去，何许此时程。

===== transformer_large =====
[5言/8句]
明月照孤城，秋空一夜生。
风生空荡潏，月满九霄明。
露入寒威动，霜凝夕魄平。
西风起归棹，一为故人情。
```

但整体上看，Transformer 对训练设置、采样策略和任务划分更敏感。

---

## 7. 结果分析

### 7.1 为什么 LSTM 表现更好

我在实验中观察到，当前任务下 LSTM 通常优于 Transformer，原因主要有：

1. 本任务是**短文本、字符级、强格式控制**任务；
2. 古诗的基本单位更接近“字”，而不是更长的词片段；
3. LSTM 对短程依赖和局部模式更敏感；
4. 在中等规模数据上，LSTM 往往比 Transformer 更容易稳定收敛。

### 7.2 为什么 Transformer 容易重复

Transformer 生成时更容易出现重复，原因包括：

1. 自注意力容易反复关注高频 token；
2. 早期使用 `argmax` 解码时会放大重复问题；
3. 任务本身的数据分布较复杂，格式控制不足时更容易崩坏。

通过改用 `temperature + top-k` 采样，重复问题得到了一定缓解。

### 7.3 为什么 test loss 后期不再下降

从 loss 曲线可以看到：训练集 loss 持续下降，测试集 loss 在一段时间后趋于平台。

这说明模型在后期主要是在继续拟合训练集，而泛化性能提升有限，即开始出现过拟合。

---

## 8. 经验与教训

第一次真正动手训练一个看起来可以正常工作的语言模型。踩了一些坑：

1. **整首诗作为一条样本** 比滑窗切片更适合古诗生成；
2. **加入体裁与句长控制 token** 对生成格式很重要；
3. **分任务训练** 比混合训练更稳定；
4. **Transformer并不总是比RNN更好** 在这种生成短文本的任务上，lstm更容易得到一个效果不错的模型；
5. **生成阶段不能只用 argmax**，采样策略对结果影响很大；
6. 数据清洗和格式识别对最终效果非常关键。

---

## 9. 总结

本次作业完成了一个基于 PyTorch 的古诗生成系统，使用LSTM与Transformer两种模型结构分别训练了3种不同规模大小的网络。
