# -*- coding: utf-8 -*-
"""
情绪分析 Web 服务
- 不修改任何既有代码
- 复用 TextRNN 模型与已训练权重 TextRNN.ckpt
- 对外提供 / 页面 与 /predict 接口
"""
import os
import pickle as pkl
import numpy as np
import torch
from flask import Flask, request, jsonify, render_template

import TextRNN  # 既有模块，保持原样

# ============== 基础配置 ==============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_PATH = os.path.join(BASE_DIR, 'simplifyweibo_4_moods.pkl')
EMBED_PATH = os.path.join(BASE_DIR, 'embedding_Tencent.npz')
CKPT_PATH = os.path.join(BASE_DIR, 'TextRNN.ckpt')

PAD_SIZE = 70
UNK, PAD = '<UNK>', '<PAD>'
CLASS_LIST = ['喜悦', '愤怒', '厌恶', '低落']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============== 加载词表 / 词向量 / 模型 ==============
print("加载词表 ...")
vocab = pkl.load(open(VOCAB_PATH, 'rb'))
print(f"词表大小: {len(vocab)}")

print("加载词向量 ...")
embedding_pretrained = torch.tensor(
    np.load(EMBED_PATH)["embeddings"].astype('float32')
)
embed = embedding_pretrained.size(1)

print("构建模型并加载权重 ...")
model = TextRNN.Model(embedding_pretrained, len(vocab), embed, len(CLASS_LIST)).to(device)
model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
model.eval()
print("模型就绪，启动服务 ...")


# ============== 文本预处理（与 load_dataset.py 保持一致） ==============
def text_to_tensor(text):
    """将一句中文评论转换为模型输入 tensor，形状 [1, PAD_SIZE]"""
    tokenizer = lambda x: [y for y in x]  # 字符级切分，与原项目一致
    token = tokenizer(text)
    seq_len = len(token)
    if seq_len < PAD_SIZE:
        token.extend([PAD] * (PAD_SIZE - seq_len))
    else:
        token = token[:PAD_SIZE]
        seq_len = PAD_SIZE
    words_line = [vocab.get(w, vocab.get(UNK)) for w in token]
    x = torch.LongTensor([words_line]).to(device)
    return x


# ============== Flask 服务 ==============
app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': '请输入评价内容'}), 400

    try:
        x = text_to_tensor(text)
        with torch.no_grad():
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)[0]
            idx = int(torch.argmax(probs).item())
        emotion = CLASS_LIST[idx]
        prob = float(probs[idx].item())
        all_probs = {CLASS_LIST[i]: round(float(probs[i].item()), 4)
                     for i in range(len(CLASS_LIST))}
        return jsonify({
            'emotion': emotion,
            'probability': round(prob, 4),
            'all_probabilities': all_probs
        })
    except Exception as e:
        return jsonify({'error': f'预测失败: {e}'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
