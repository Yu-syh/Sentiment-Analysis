import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report


def evaluate(class_list, model, data_iter, test=False, device=torch.device("cpu")):
    model.eval()
    loss_total = 0
    all_pred = []
    all_label = []
    with torch.no_grad():
        for texts, seq_len, labels in data_iter:
            # 数据放到GPU
            texts = texts.to(device)
            seq_len = seq_len.to(device)
            labels = labels.to(device)
            outputs = model(texts)
            loss = F.cross_entropy(outputs, labels)
            loss_total += loss.item()
            pred = torch.max(outputs, 1)[1]
            all_pred.extend(pred.cpu().numpy())
            all_label.extend(labels.cpu().numpy())
    model.train()
    avg_loss = loss_total / len(data_iter)
    acc = sum(p == l for p, l in zip(all_pred, all_label)) / len(all_label)
    if test:
        report = classification_report(all_label, all_pred, target_names=class_list)
    else:
        report = ""
    return acc, avg_loss, report


def test(model, test_iter, class_list, device):
    # test
    # model.load_state_dict(torch.load('TextRNN.ckpt'))
    model.eval()#进入测试模式，w只有读的权限
    test_acc, test_loss, test_report = evaluate(class_list, model, test_iter, test=True, device=device)
    msg = 'Test Loss: {0:>5.2},  Test Acc: {1:>6.2%}'
    print(msg.format(test_loss, test_acc))
    print(test_report)


def train(model, train_iter, dev_iter, test_iter, class_list, device):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    total_batch = 0
    last_improve = 0
    best_dev_loss = float('inf')
    flag = False
    epoch_num = 20

    for epoch in range(epoch_num):
        print(f'Epoch [{epoch+1}/{epoch_num}]')
        for i, (texts, seq_len, labels) in enumerate(train_iter):
            # 数据迁移GPU
            texts = texts.to(device)
            seq_len = seq_len.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(texts)
            loss = F.cross_entropy(outputs, labels)
            # 反向传播更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_batch += 1

            # ==========【注释掉刷屏打印！！】==========
            # print(i, (texts, seq_len, labels))
            # print('outputs的结果: ', outputs, outputs.size())

        # =====================
        # 一轮epoch跑完，才执行验证
        # =====================
        dev_acc, dev_loss, _ = evaluate(class_list, model, dev_iter, test=False, device=device)
        print(f"Iter: {total_batch:>6}, Val Loss: {dev_loss:>5.2}, Val Acc: {dev_acc:>6.2%}")

        # 判断是否是最好模型，保存权重
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            last_improve = total_batch
            torch.save(model.state_dict(), "TextRNN.ckpt")
            print(">>> 保存当前最优模型！")

        # 早停判断：距离上次提升超过10000个batch就停止
        if total_batch - last_improve > 10000:
            print("No optimization for a long time, auto-stopping...")
            flag = True
            break
        print("-" * 50)
    if flag:
        print("训练提前结束")
    else:
        print("20轮Epoch全部跑完")

    # 加载最好的模型，跑测试集
    model.load_state_dict(torch.load("TextRNN.ckpt", map_location=device))
    test(model, test_iter, class_list, device)
