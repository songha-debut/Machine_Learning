# -*- coding: utf-8 -*-

# PyTorch 0.4.1, https://pytorch.org/docs/stable/index.html

# =============================================================================
#  @article{zhang2017beyond,
#    title={Beyond a {Gaussian} denoiser: Residual learning of deep {CNN} for image denoising},
#    author={Zhang, Kai and Zuo, Wangmeng and Chen, Yunjin and Meng, Deyu and Zhang, Lei},
#    journal={IEEE Transactions on Image Processing},
#    year={2017},
#    volume={26}, 
#    number={7}, 
#    pages={3142-3155}, 
#  }
# by Kai Zhang (08/2018)
# cskaizhang@gmail.com
# https://github.com/cszn
# modified on the code from https://github.com/SaoYan/DnCNN-PyTorch
# =============================================================================

# run this to train the model

# =============================================================================
# For batch normalization layer, momentum should be a value from [0.1, 1] rather than the default 0.1. 
# The Gaussian noise output helps to stablize the batch normalization, thus a large momentum (e.g., 0.95) is preferred.
# =============================================================================

import argparse
import re
import os, glob, datetime, time
import numpy as np
import random
import torch
import torch.nn as nn
from torch.nn.modules.loss import _Loss
import torch.nn.init as init
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
import data_generator as dg
from data_generator import DenoisingDataset

import matplotlib.pyplot as plt


# Params 参数设置：batch_size一个批次处理大小（批量）；train_data训练数据；sigma添加的噪声值；epoch：将整个训练数据集完整通过神经网络的次数；lr学习率
# default=值，type=类型
parser = argparse.ArgumentParser(description='PyTorch DnCNN')
parser.add_argument('--model', default='DnCNN-B', type=str, help='choose a type of model: DnCNN-S, DnCNN-B/CDnCNN-B, DnCNN-3')
parser.add_argument('--batch_size', default=128, type=int, help='batch size')
parser.add_argument('--train_data', default='data/Train400', type=str, help='path of train data')
parser.add_argument('--sigma', default='50', type=str, help='noise level') # '0,55'
parser.add_argument('--downsampling_factor', type=str, default='1,4') # '1,4'
parser.add_argument('--jpeg_quality', type=str, default='5,99') # '5,99'
parser.add_argument('--epoch', default=180, type=int, help='number of train epoches')
parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate for Adam')
args = parser.parse_args()

# if args.sigma is not None:
#     args.sigma = list(map(lambda x: int(x), args.sigma.split(',')))
#
# if args.downsampling_factor is not None:
#     args.downsampling_factor = list(map(lambda x: int(x), args.downsampling_factor.split(',')))
#
# if args.jpeg_quality is not None:
#     args.jpeg_quality = list(map(lambda x: int(x), args.jpeg_quality.split(',')))

batch_size = args.batch_size
cuda = torch.cuda.is_available()
n_epoch = args.epoch
sigma = args.sigma
downsampling_factor = args.downsampling_factor
jpeg_quality = args.jpeg_quality

save_dir = os.path.join('models', args.model + '_' + 'sigma' + str(sigma)) # 权重文件保存路径


if not os.path.exists(save_dir):
    os.mkdir(save_dir)

# 模型结构
class DnCNN(nn.Module):
    def __init__(self, depth=17, n_channels=64, image_channels=1, use_bnorm=True, kernel_size=3):
        super(DnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        layers = []

        # 第一层使用了偏置，中间层没使用，默认bias为True
        # 一般是跟BN的Conv的bias为False，因为对BN的计算没用，可以减少计算量。如果不考虑计算量，加不加都行
        layers.append(nn.Conv2d(in_channels=image_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=True))
        layers.append(nn.ReLU(inplace=True))
        #第二层-n层：
        for _ in range(depth-2):
            layers.append(nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=False))
            # eps避免计算标准差分母为0，一般为1e-5（默认）或1e-4
            # momentum更新率，一般为0.9或0.95；默认为0.1，即只使用新批次的10%数据，之前的90%来自移动平均值
            # 切块的数据形式，BN的动量接近1会比较好
            layers.append(nn.BatchNorm2d(n_channels, eps=0.0001, momentum = 0.95))
            layers.append(nn.ReLU(inplace=True))
        # 最后一层：
        layers.append(nn.Conv2d(in_channels=n_channels, out_channels=image_channels, kernel_size=kernel_size, padding=padding, bias=False))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x):
        y = x
        out = self.dncnn(x) # 带噪声图像经过网络得到噪声
        return y-out    # 模型输出是预测的干净图像 y是噪声图像，out是噪声

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.orthogonal_(m.weight)
                print('init weight')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

# 损失函数定义
class sum_squared_error(_Loss):  # PyTorch 0.4.1
    """
    Definition: sum_squared_error = 1/2 * nn.MSELoss(reduction = 'sum')
    The backward is defined as: input-target
    """
    def __init__(self, size_average=None, reduce=None, reduction='sum'):
        super(sum_squared_error, self).__init__(size_average, reduce, reduction)

    def forward(self, input, target):
        # return torch.sum(torch.pow(input-target,2), (0,1,2,3)).div_(2)
        return torch.nn.functional.mse_loss(input, target, size_average=None, reduce=None, reduction='sum').div_(2)

# 找到最后一个保存的模型的epoch
def findLastCheckpoint(save_dir):
    file_list = glob.glob(os.path.join(save_dir, 'model_*.pth'))
    if file_list:
        epochs_exist = []
        for file_ in file_list:
            result = re.findall(".*model_(.*).pth.*", file_)
            epochs_exist.append(int(result[0]))
        initial_epoch = max(epochs_exist)
    else:
        initial_epoch = 0
    return initial_epoch

# 日志
def log(*args, **kwargs):
     print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S:"), *args, **kwargs)


if __name__ == '__main__':
    # model selection
    print('===> Building model')

    if args.model == 'DnCNN-S':
        model = DnCNN(depth=17)
    elif args.model == 'DnCNN-B' or args.model == 'CDnCNN-B':
        model = DnCNN(depth=17)

    initial_epoch = findLastCheckpoint(save_dir=save_dir)  # load the last model in matconvnet style

    if initial_epoch > 0:
        print('resuming by loading epoch %03d' % initial_epoch)
        # model.load_state_dict(torch.load(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch)))
        model = torch.load(os.path.join(save_dir, 'model_%03d.pth' % initial_epoch)) # 如果有训练过的模型，载入最近的一个
    model.train()
    # criterion = nn.MSELoss(reduction = 'sum')  # PyTorch 0.4.1
    criterion = sum_squared_error()
    if cuda:
        model = model.cuda()
         # device_ids = [0]
         # model = nn.DataParallel(model, device_ids=device_ids).cuda()
         # criterion = criterion.cuda()

    # 这里与论文不同，论文是SGD，1e-1降到1e-4，50个epoch
    # 本例是180个epoch，初始学习率为1e-3，每30个epoch降低20%
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.2)  # learning rates
    for epoch in range(initial_epoch, n_epoch):

        scheduler.step(epoch)  # step to the learning rate in this epcoh
        xs = dg.datagenerator(data_dir=args.train_data) # 读取数据，xs为(n,h,w,1)或(n,h,w,3)
        xs = xs.astype('float32')/255.0 # 归一化
        xs = torch.from_numpy(xs.transpose((0, 3, 1, 2)))  # nhwc ——> nchw
        # # TODO 1.修改噪声水平的输入, 每个epoch以随机噪声level输入
        #if len(sigma) == 1:
        #    sigma = sigma[0]
        #else:
        #    sigma = random.randint(sigma[0], sigma[1])
        DDataset = DenoisingDataset(xs, sigma, downsampling_factor, jpeg_quality) # 带噪和不带噪的所有图像块tensor

        # # TODO 可视化patch对
        # for i in range(len(DDataset)):
        #     batch_y, batch_x = DDataset[i]
        #     print(batch_y.size())
        #     print(batch_x.size())
        #     y_show = batch_y.permute(1, 2, 0).numpy()
        #     x_show = batch_x.permute(1, 2, 0).numpy()
        #     fig, axes = plt.subplots(1, 2)
        #     # 关闭坐标轴
        #     for ax in axes:
        #         ax.axis('off')
        #
        #     axes[0].imshow(y_show)
        #     axes[1].imshow(x_show)
        #     plt.show()

        DLoader = DataLoader(dataset=DDataset, num_workers=8, drop_last=True, batch_size=batch_size, shuffle=True) # 训练集
        #数据集制作是将n个块分给128批次，DLoader的长度为 n / 128
        epoch_loss = 0
        start_time = time.time()

        for n_count, batch_yx in enumerate(DLoader): # 读取训练集
                optimizer.zero_grad()
                if cuda:
                    batch_x, batch_y = batch_yx[1].cuda(), batch_yx[0].cuda()
                # batch_x是干净图像，batch_y是带噪声图像
                # 损失是模型预测的去噪图像与干净图像之间的MSE，训练的目的就是让这个损失最小，模型参数最优
                loss = criterion(model(batch_y), batch_x)
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()
                if n_count % 10 == 0: # 每10个epoch输出一下，每个mini-batch下的平均损失
                    print('%4d %4d / %4d loss = %2.4f' % (epoch+1, n_count, xs.size(0)//batch_size, loss.item()/batch_size))
        elapsed_time = time.time() - start_time

        # 保存日志
        log('epcoh = %4d , loss = %4.4f , time = %4.2f s' % (epoch+1, epoch_loss/n_count, elapsed_time))
        np.savetxt('train_result.txt', np.hstack((epoch+1, epoch_loss/n_count, elapsed_time)), fmt='%2.4f')
        # torch.save(model.state_dict(), os.path.join(save_dir, 'model_%03d.pth' % (epoch+1)))

        # 保存每个epoch下的模型
        torch.save(model, os.path.join(save_dir, 'model_%03d.pth' % (epoch+1)))

        # TODO 1.缺验证过程
        # 虽然论文没有验证，只有训练完测试模型。但是，不验证不知道训练是否正确，而且最后一轮的模型不一定是最优的
        # TODO 2.缺少loss、PSNR、SSIM指标随训练过程的变化
        # 1和2结合，再修改模型结构，可以画出来论文图2
        # 用BSD68验证，就能知道我们的复现最优模型的PSNR与论文表2对比
        # TODO 3.缺少DnCNN-S，noise level如果是范围了怎么办？
        # TODO 4.缺少DnCNN-3，如何将3种任务整合在一起？

        # 复现流程
        # 1.先按给出的源码操作，尽量不改动代码的情况下训练出DnCNN-S、B、3,包括灰度、彩色等
        # 2.然后添加对应的功能重新训练（将参数改为与论文中一致），尽量复现出论文中的各种图，论文中的图基本上是matlab制作的，我们用python尽量实现
        # 3.更换处理方式，提升指标（另一个DnCNN复现，差别挺大，对比看看不同，学习为主）





