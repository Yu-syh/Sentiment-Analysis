import os
from tqdm import tqdm  #python第3方, 显示进度条
import pickle as pkl  #标准库, 打包python数据

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_VOCAB_SIZE = 4760  # 词表长度限制
UNK = '<UNK>'
PAD = '<PAD>'  # 未知字, padding符号 今天天气真好, 我呐要去打球→今天天气真好, <UNK>要去打球<PAD><PAD><PAD>
'''任务: 将整个语料库的字得到独一无二的编码,一共有多少个字-->统计'''
def build_vocab(file_path, max_size, min_freq):
    '''功能: 基于文本内容建立词表vocab, vocab中包含语料库中的字
    参数file_path: 需要读取的语料库的路径
    max_size: 获取词频最高的前max_size个词.#
    min_freq: 剔除字频低于min_freq个的词'''
    tokenizer = lambda x: [y for y in x]  # , def 简单的函数定义了一个函数tokenizer, 功能为分字
    vocab_dic = {}  #用于保存词的字典 , 统计每个字出现的次数, 语料库中的字1w个,
    with open(file_path, 'r', encoding='UTF-8') as f:
        i = 0  #
        for line in tqdm(f):#用来显示循环的进度条
            if i ==0:  #跳过文件种第1行表头内容
                i += 1
                continue
            lin = line[2:].strip() #获取评论内容, 剔除标签。不用split分割, 因为评论内容中可能会存在逗号。
            if not lin:  #如果lin中没有内容则continue
                continue
            for word in tokenizer(lin): #[啊,呀,呀,。。。]
                vocab_dic[word] = vocab_dic.get(word, 0) + 1  #get: 查看字典vocab_dic是否存在word键, 存在返回对应的值, 否则返回0, 统计每
        vocab_list = sorted([_ for _ in vocab_dic.items() if _[1] > min_freq], key=lambda x: x[1], reverse=True)[:max_size]
        vocab_dic = {word_count[0]: idx for idx, word_count in enumerate(vocab_list)}
        vocab_dic.update({UNK: len(vocab_dic), PAD: len(vocab_dic) + 1})#{'<UNK>':4760, '<PAD>':4761}
        print(vocab_dic)
        pkl.dump(vocab_dic, open(os.path.join(BASE_DIR, 'simplifyweibo_4_moods.pkl'), 'wb'))#现在我完成: 统计了所有的文字, 并将每一个独一无二的文字都赋予了独特编码。
        print(f"Vocab size: {len(vocab_dic)}")#将评论的内容, 根据你现在词表vocab_dic,转换为词向量
    return vocab_dic

if __name__ == "__main__":#当自己直接执行本文件代码, 会运行main中的代码
    vocab = build_vocab(os.path.join(BASE_DIR, 'simplifyweibo_4_moods.csv'), MAX_VOCAB_SIZE,3)#如果某个字在整个语料库中一共就出现3次
    print('结束')
#如果是调用本代码, 则不会执行main中的代码
