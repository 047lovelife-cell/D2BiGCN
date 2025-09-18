import os
import time

import smtplib
from email.mime.text import MIMEText
from email.header import Header
from email.utils import parseaddr, formataddr

import torch
import torch.nn as nn
import numpy as np
# import matplotlib.pyplot as plt
import torch.nn.functional as F
# from sklearn.manifold import TSNE
from BiGCN import BiGCN, BiGCN_X, BiGCN_A
from util_functions import get_data_split, get_acc, setup_seed, use_cuda, cal_rbf_dist
from util_functions import load_data_set, symmetric_normalize_adj
from util_functions import BarlowTwinsLoss 

device = use_cuda()
# device = torch.device('cuda:0')

# setup_seed(11)


def visualize_features(features, labels, title="Feature Visualization", save_path=None):
    """
    使用 t-SNE 对特征进行降维并可视化。
    :param features: 特征矩阵，形状为 (num_samples, feature_dim)
    :param labels: 标签数组，形状为 (num_samples,)
    :param title: 可视化标题
    """
    features = features.cpu().numpy()
    labels = labels.cpu().numpy()

    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis', s=5)
    plt.colorbar(scatter, label='Class labels')
    plt.title(title)
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    if save_path:
        plt.savefig(save_path, format='png', dpi=300, bbox_inches='tight')

def send_email(subject, content, receiver_email):
    # 邮件发送配置
    sender_email = "your_send_email@163.com"
    password = "your_password"
    smtp_server = "smtp.163.com"
    smtp_port = 25

    # 创建邮件
    message = MIMEText(content, 'plain', 'utf-8')
    message['Subject'] = Header(subject, 'utf-8')
    message['From'] = sender_email
    message['To'] = receiver_email

    # 添加图片附件
    #for image_path in image_paths:
    #    with open(image_path, 'rb') as f:
    #        img = MIMEImage(f.read())
    #        img.add_header('Content-Disposition', 'attachment', filename=os.path.basename(image_path))
    #        message.attach(img)

    # 发送邮件
    try:
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(sender_email, password)
            server.sendmail(sender_email, receiver_email, message.as_string())
        print("邮件发送成功")
    except Exception as e:
        print(f"邮件发送失败: {e}")


def train(args):
    [c_train, c_val] = args.train_val_class
    idx, labellist, G, features, csd_matrix = load_data_set(args.dataset)
    csd_matrix_1nn_graph = cal_rbf_dist(data=csd_matrix.numpy(), n_neighbors=2, t=1.0)
    G = symmetric_normalize_adj(G).todense()
    csd_matrix_1nn_graph = symmetric_normalize_adj(csd_matrix_1nn_graph).todense()

    # my_feature_list = get_lrw_pre_calculated_feature_list(features, torch.FloatTensor(G), k=args.k, beta=args.beta)
    idx_train, idx_test, idx_val = get_data_split(c_train=c_train, c_val=c_val, idx=idx, labellist=labellist)
    y_true = np.array([int(temp[0]) for temp in labellist])  # [n, 1]
    y_true = torch.from_numpy(y_true).type(torch.LongTensor).to(device)

    num_sample = features.shape[0]
    num_class = torch.unique(y_true).shape[0]

    num_label_sample = len(idx_train)
    Y_true = torch.zeros([num_label_sample, num_class])
    for i1 in range(num_label_sample):
        Y_true[i1, y_true[i1]] = 1
    G = torch.tensor(data=G).to(device)
    csd_matrix_1nn_graph = torch.tensor(data=csd_matrix_1nn_graph, dtype=torch.float32).to(device)
    csd_matrix = csd_matrix.to(device)
    features = features.to(device)
    # model = DGPN(n_in=my_feature_list[0].shape[1], n_h=args.n_hidden, dropout=args.dropout).to(device)
    model_X = BiGCN_X(n_in=features.shape[1], n_h=num_class, dropout=args.dropout).to(device)
    model_A = BiGCN(n_in=csd_matrix.shape[1], n_h=num_sample, dropout=args.dropout).to(device)
    criterion_X = nn.CrossEntropyLoss()
    criterion_A = nn.CrossEntropyLoss()
    barlow_loss = BarlowTwinsLoss(lambda_coeff=args.lambda_coeff)

    optimiser_X = torch.optim.Adam(model_X.parameters(), lr=args.lr, weight_decay=args.wd)
    optimiser_A = torch.optim.Adam(model_A.parameters(), lr=args.lr, weight_decay=args.wd)
    time_str = time.strftime('%Y-%m-%d=%H-%M-%S', time.localtime())
    os.makedirs(name='./DBiGCN/' + time_str + '/')
    result_dir = './DBiGCN/' + time_str + '/'
    result_file = open(file=result_dir + 'DBiGCN_Cora.txt', mode='w')
    alpha_arr = np.array([0.01, 0.1, 0, 1, 10, 100])
    beta_arr = np.array([0.01, 0.1, 0, 1, 10, 100])
    image_paths = []

    result_str_total = ""
    for alpha in alpha_arr:
        for beta in beta_arr:
            for epoch in range(args.n_epochs + 1):
                model_X.train()
                model_A.train()
                optimiser_X.zero_grad()
                optimiser_A.zero_grad()
        
                Y_X, features_X = model_X(X=features, S_X=G, S_A=csd_matrix_1nn_graph)
                Y_A, features_A = model_A(X=csd_matrix, S_X=csd_matrix_1nn_graph, S_A=G)

                # cross entropy loss1

                loss_Y_X = criterion_X(Y_X[idx_train], y_true[idx_train])
                loss_Y_A = criterion_A(Y_A.T[idx_train], y_true[idx_train])
                

                Y_X = F.softmax(input=Y_X, dim=1)
                Y_A = F.softmax(input=Y_A, dim=0)
                diff1 = torch.mm(Y_X[idx_train, :], Y_A[:, idx_train])
                diff2 = torch.mm(Y_true, Y_true.T).to(device)
                loss_consistent = torch.norm(input=diff1 - diff2, p='fro')
                loss_consistent = loss_consistent * loss_consistent
                # 计算Barlow Twins损失
                barlow_loss_value = barlow_loss(Y_X, Y_A)

                loss = loss_Y_X + alpha * loss_Y_A + beta * 0.000001 * loss_consistent + barlow_loss_value
                # pres_X = np.argmax(Y_X.cpu().detach(), 1)
                # pres_A = np.argmax(Y_A.cpu().detach(), 1)
                loss.backward()
                optimiser_X.step()
                optimiser_A.step()
            model_X.eval()
            model_A.eval()
            Y_X, features_X = model_X(X=features, S_X=G, S_A=csd_matrix_1nn_graph)
            
            # features_X = features_X.detach()
            # save_path_X = os.path.join(result_dir, f"features_X_alpha{alpha}_beta{beta}.png")
            # visualize_features(features_X, y_true, title=f"Features_X Visualization (alpha={alpha}, beta={beta})", save_path=save_path_X)
            # image_paths.append(save_path_X)

            Y_A, features_A = model_A(X=csd_matrix, S_X=csd_matrix_1nn_graph, S_A=G)

            test_acc_X = get_acc(Y_X[idx_test], y_true[idx_test], c_train=c_train, c_val=c_val, model='test')
            test_acc_A = get_acc(Y_A.T[idx_test], y_true[idx_test], c_train=c_train, c_val=c_val, model='test')
            #print('Evaluation!', 'alpha:', alpha, 'beta:', beta, 'Test_acc_X:', test_acc_X, 'Test_acc_A:', test_acc_A, "+++", file=result_file)
            result_line = 'Evaluation!', 'alpha:', alpha, 'beta:', beta, 'Test_acc_X:', test_acc_X, 'Test_acc_A:', test_acc_A, "+++"
            #result_feature = 'Features_X shape:', {features_X.shape}, 'Features_X:', features_X[:5], 'Features_A shape:', features_A.shape, 'Features_A:', features_A[:5]
            print(result_line)
            # print(result_feature)
            # print(result_line, file=result_file)
            result_str_total += str(result_line) + "\n"
            result_file.flush()
    
    email_subject = "DBiGCN Train Finished: " + str(args)
    email_content = result_str_total
    send_email(email_subject, email_content, "your_email@example.com")

if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser(description='MODEL')
    parser.add_argument("--dataset", type=str, default='cora', choices=['cora', 'citeseer', 'C-M10-M'],
                        help="dataset")
    parser.add_argument("--dropout", type=float, default=0, help="dropout probability")
    parser.add_argument("--train-val-class", type=int, nargs='*', default=[3, 0],
                        help="the first #train_class and #validation classes")
    parser.add_argument("--lr", type=float, default=0.0001, help="learning rate")
    parser.add_argument("--n-epochs", type=int, default=10000, help="number of training epochs")
    # parser.add_argument("--n-hidden", type=int, default=128, help="number of hidden layers")
    parser.add_argument("--wd", type=float, default=0.0001, help="Weight for L2 loss")
    # parser.add_argument("--k", type=int, default=3, help="k-hop neighbors")
    # parser.add_argument("--beta", type=float, default=0.7,
    #                     help="probability of staying at the current node in a lazy random walk")
    # parser.add_argument("--alpha", type=float, default=1.0, help="hyper-parameter for local loss")
    parser.add_argument("--lambda_coeff", type=float, default=5e-3, help="Lambda coefficient for Barlow Twins loss")

    args = parser.parse_args()
    print(args)
    train(args)
