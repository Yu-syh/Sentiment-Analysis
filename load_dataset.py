import os
from tqdm import tqdm
import pickle as pkl
import random
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UNK, PAD = '<UNK>', '<PAD>'  # 未知字，padding符号
def load_dataset(path, pad_size=70):#将预料库中的每一条句子转换为独热编码
    contents = [] #用来存储转换为数值标号的句子
    vocab = pkl.load(open(os.path.join(BASE_DIR, 'simplifyweibo_4_moods.pkl'), 'rb')) #读取vocab文件，pkl最大的特点：存的时候是什么类型的数据，读取
    tokenizer = lambda x: [y for y in x] #他用于将文字分成1个有一个的最小单元。
    with open(path, 'r', encoding='UTF-8') as f:
        i = 0
        for line in tqdm(f):
            if i ==0:
                i += 1
                continue
            if not line:  #是不是空行
                continue
            label = int(line[0])
            content = line[2:].strip('\n')
            words_line = []
            token = tokenizer(content)  # 将每一行的内容进行分字
            seq_len = len(token) #获取一行实际内容的长度
            if pad_size:#判断每条评论是否超过70个字
                if len(token) < pad_size:  # 如果一行的字少于70，则补充<PAD>
                    token.extend([PAD] * (pad_size - len(token)))
                else:  # 如果一行的字大于70个字，则只取前70个字
                    token = token[:pad_size]  # 如果一条评论的字大于或等于70个字，索引的切分
                    seq_len = pad_size  # 当前评论的长度
            # word to id
            for word in token:
                words_line.append(vocab.get(word, vocab.get(UNK)))#把每一条评论转换为独热编码
            contents.append((words_line, int(label), seq_len))
    random.shuffle(contents)#打乱顺序
    train_data = contents[:int(len(contents)*0.8)]#前80%的评论数据作为训练集
    dev_data = contents[int(len(contents)*0.8) : int(len(contents)*0.9)]#把80%~90%的评论数据集作为验证数据
    test_data = contents[int(len(contents) * 0.9):]#90%~最后的数据作为测试数据集
    return vocab, train_data, dev_data, test_data

class DatasetIterater(object):#用来打包数据  3用法
    '''将数据batches切分为batch_size的包。'''
    def __init__(self, batches , batch_size,device):
        self.batch_size = batch_size
        self.batches = batches        #1285  128
        self.n_batches = len(batches) // batch_size   #数据划分batch的数量
        self.residue = False          #记录划分后的数据是否存在剩余的数据
        if len(batches) % self.n_batches != 0:#表示有余数
            self.residue = True
        self.index = 0  #处理了多少个包数据
        self.device = device

    def _to_tensor(self, datas):#自己定义的一个函数，并不是内置的函数功能  2用法
        x = torch.LongTensor([_[0] for _ in datas]).to(self.device)#评论内容
        y = torch.LongTensor([_[1] for _ in datas]).to(self.device)#评论情感
        # pad前的长度(超过pad_size的设为pad_size)
        seq_len = torch.LongTensor([_[2] for _ in datas]).to(self.device)
        return (x, seq_len, y) # (([23,34,...13],70),2)

    def __next__(self):#用于定义迭代器对象中的下一个元素，当一个对象实现了__next__方法时，它可以被用于创建迭代器对象。
        if self.residue and self.index == self.n_batches: #当读取到数据的最后一个batch：
            batches = self.batches[self.index * self.batch_size: len(self.batches)]
            self.index += 1
            batches = self._to_tensor(batches)#转换数据类型tensor
            return batches

        elif self.index > self.n_batches: #当读取完最后一个batch时：
            self.index = 0
            raise StopIteration    #为了防止迭代永远进行，我们可以使用StopIteration(停止迭代)语句

        else: #当没有读取到最后一个batch时：
            batches = self.batches[self.index * self.batch_size: (self.index + 1) * self.batch_size]#提取当前batchsi
            self.index += 1
            batches = self._to_tensor(batches)
            return batches

    def __iter__(self):
        return self

    def __len__(self):
        if self.residue:
            return self.n_batches + 1
        else:
            return self.n_batches #dataload





if __name__ == "__main__":#数据的预处理：1、将所有的评论都转换为独热编码，2、提取出 训练集、验证集、测试集。
    vocab, train_data, dev_data, test_data = load_dataset(os.path.join(BASE_DIR, 'simplifyweibo_4_moods.csv'))
    print(train_data, dev_data, test_data )
    print('结束')
    # 将train_data、dev_data、test_data数据内容保存为pkl文件，分别后面直接读取。
    #当我们自己写一个函数的时候，调试，函数调试好。
