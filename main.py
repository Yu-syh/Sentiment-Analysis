import os
import torch
import numpy as np
import load_dataset, TextRNN
from train_eval_test import train

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 自动判断是否有可用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
np.random.seed(1)#np.random.seed: 用于设置随机数生成器的种子。为了保证每一次运行numpy产生的数据都是稳定
torch.manual_seed(1)#torch.manual_seed是用于设置PyTorch中随机数生成器的种子的函数。它将为当前进程设置一个随机种子。
torch.cuda.manual_seed_all(1)#是用于设置所有CUDA设备的随机种子的函数。它将为每个CUDA设备设置相同的随机种子，以确保在不同的
torch.backends.cudnn.deterministic = True
#torch.backends.cudnn.deterministic: 用于控制使用cudnn库时的算法是否确定。如果将这个标志设置为True，每次返回的卷积算法将是
# 如果配合上设置Torch的随机种子为固定值的话，可以保证每次运行网络的时候输入是固定的。

vocab, train_data, dev_data, test_data = load_dataset.load_dataset(os.path.join(BASE_DIR, 'simplifyweibo_4_moods.csv'))

train_iter = load_dataset.DatasetIterater(train_data, 128, device)#128条数据打包。
dev_iter = load_dataset.DatasetIterater(dev_data, 128, device)
test_iter = load_dataset.DatasetIterater(test_data, 128, device)

embedding_pretrained = torch.tensor(np.load(os.path.join(BASE_DIR, 'embedding_Tencent.npz'))["embeddings"].astype('float32'))
# embedding_pretrained = None     #不使用外部训练的词向量，
embed = embedding_pretrained.size(1) if embedding_pretrained is not None else 300#词向量200
class_list = ['喜悦','愤怒', '厌恶', '低落']
num_classes = len(class_list)
model = TextRNN.Model(embedding_pretrained,len(vocab),embed,num_classes).to(device)
train(model, train_iter, dev_iter, test_iter, class_list, device)

