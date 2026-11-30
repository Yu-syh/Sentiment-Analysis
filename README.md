# 中文文本情绪分析（TextRNN + Flask）

基于双向 LSTM（TextRNN）的中文短文本四分类情绪分析项目，包含训练脚本与 Flask Web 演示页面。

情绪类别：`喜悦`、`愤怒`、`厌恶`、`低落`。

## 项目结构

```
.
├── app.py               # Flask Web 服务，加载已训练模型提供预测接口
├── templates/
│   └── index.html       # 前端页面（输入文本、展示概率条）
├── TextRNN.py           # 模型定义：Embedding + 双向 LSTM + 全连接
├── load_dataset.py      # 语料读取、字级编码、padding 与 batch 迭代器
├── build_vocab.py       # 构建字级词表，输出词表 pkl
├── train_eval_test.py   # 训练、验证、测试与模型保存、早停
├── main.py              # 训练入口（固定随机种子，逐步跑通全流程）
├── requirements.txt
└── .gitignore
```

## 环境依赖

```bash
pip install -r requirements.txt
```

Python 3.8+，CPU 即可运行，有 CUDA 时自动使用 GPU。

## 数据与模型文件说明

为控制仓库体积，以下文件**未纳入版本管理**，需在本地准备：

| 文件 | 大小 | 用途 | 获取方式 |
| --- | --- | --- | --- |
| `simplifyweibo_4_moods.csv` | ~68 MB | 训练语料，格式 `label,review` | 自行下载公开的微博情绪数据集，或使用自己的同格式数据 |
| `embedding_Tencent.npz` | ~4.1 MB | 预训练字向量（键名 `embeddings`） | 自行准备腾讯词向量转换后的 npz |
| `TextRNN.ckpt` | ~8.3 MB | 训练得到的最优模型权重 | 运行 `python main.py` 训练后生成 |
| `simplifyweibo_4_moods.pkl` | ~42 KB | 字级词表 | 运行 `python build_vocab.py` 生成（已随仓库提供） |

将 `simplifyweibo_4_moods.csv` 与 `embedding_Tencent.npz` 放在项目根目录即可。

## 使用步骤

1. 构建词表（生成 `simplifyweibo_4_moods.pkl`）：

```bash
python build_vocab.py
```

2. 训练模型（生成 `TextRNN.ckpt`，并在测试集上输出分类报告）：

```bash
python main.py
```

3. 启动 Web 服务：

```bash
python app.py
```

浏览器访问 `http://localhost:5000`，输入中文文本即可获得情绪类别与四类概率。

## 接口

`POST /predict`

请求体：

```json
{ "text": "今天真的太开心了！" }
```

响应：

```json
{
  "emotion": "喜悦",
  "probability": 0.93,
  "all_probabilities": { "喜悦": 0.93, "愤怒": 0.02, "厌恶": 0.01, "低落": 0.04 }
}
```

## 说明

- 模型为字符级（按单字切分），输入截断/补齐到 70 个字。
- 数据集来自公开微博语料，仅用于学习与研究；如需公开原始语料，请自行确认其授权与隐私合规要求。