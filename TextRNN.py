import torch
import torch.nn as nn

class Model(nn.Module):#名字随意定义 2个用法
    def __init__(self, embedding_pretrained, n_vocab, embed, num_classes):
        super(Model, self).__init__()
        if embedding_pretrained is not None:# 4761 pad 告诉模型padding_idx是4761，如果没有预训练的词向量模型，那么就需要
            self.embedding = nn.Embedding.from_pretrained(embedding_pretrained, padding_idx = n_vocab-1, freeze=False)
        else:
            #freeze: 指定是否冻结embedding层的权重。True则embedding层的权重在训练过程中不会
            self.embedding = nn.Embedding(n_vocab, embed, padding_idx = n_vocab - 1)#如果新训练embedding使用本行
        #padding_idx默认为None，如果指定，则padding_idx对应的参数PAD不会对梯度产生影响，因此在padding_idx处词嵌入向量在训练过
        self.lstm = nn.LSTM(embed, 128, 3, bidirectional=True, batch_first=True, dropout=0.3)
        #128为每一层中每个隐状态中的U、W、V的神经元个数，resnet()
        # 3为隐藏层 层的个数,batch_first=True表示输入和输出张量将以(batch, seq, feature) 而不是(seq, batch, feature) ' 提
        # bidirectional = True: 指定LSTM是双向的。网络会同时从前向后和从后向前处理输入序列，两个方向的输出结合起来。通常可以帮助
        # dropout = 0.3: 这指定了在LSTM层中使用的dropout比例。Dropout是一种正则化技术，用于防止网络在训练过程中。
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len] 句子id
        out = self.embedding(x)    # [batch, seq, embed_dim]
        out, _ = self.lstm(out)    # out: [batch, seq, 2*128]
        # 取最后一个时间步的输出作为句子表征
        out = out[:, -1, :]        # [batch, 256]
        out = self.fc(out)         # [batch, num_classes]
        return out
