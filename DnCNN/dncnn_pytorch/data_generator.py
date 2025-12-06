# -*- coding: utf-8 -*-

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

# no need to run this code separately


import glob
import cv2
import numpy as np
# from multiprocessing import Pool
from torch.utils.data import Dataset
import torch
import random
from torchvision import transforms
import io
import PIL.Image as pil_image

# 固定数据增强的情况下，块大小为40，步长为10，BSD400图像块数量为238336，与128 * 1600接近
# BSD400固定数据增强的情况下，块大小为50，步长为7，BSD400图像块数量为386688，与128 * 3000接近
# CBSD432,块大小为50，步长为19，BSD400图像块数量为421632，与128 * 3000接近
# 固定数据增强的情况下，块大小为50，步长为4，BSD400图像块数量为1146752，与128 * 8000接近
# T291，块大小为50，步长为4，图像块数量为1031936，与128 * 8000接近
patch_size, stride = 50, 7     # 图像块大小，步长
aug_times = 1   # 每个图像块增强次数
scales = [1, 0.9, 0.8, 0.7] # 数据增强缩放
batch_size = 128    # mini-batch大小

class DenoisingDataset(Dataset):
    """Dataset wrapping tensors.
    Arguments:
        xs (Tensor): clean image patches， (n,c,h,w)四维张量，在训练前制作好，n是总图像块数量
        sigma: noise level, e.g., 25
    """
    def __init__(self, xs, sigma):
        super(DenoisingDataset, self).__init__()
        self.xs = xs
        self.sigma = sigma

    def __getitem__(self, index):
        batch_x = self.xs[index]  # 每个图像块
        # TODO 1.修改噪声水平的输入, 每个图像块添加随机噪声level
        if len(self.sigma) == 1:
            sigma = self.sigma[0]
        else:
            sigma = random.randint(self.sigma[0], self.sigma[1])
        # 噪声生成：生成与batch_x相同形状满足标准正太分布的张量，然后按元素乘[0,255]像素范围内的噪声标准差
        noise = torch.randn(batch_x.size()).mul_(sigma/255.0)
        batch_y = batch_x + noise
        return batch_y, batch_x

    def __len__(self):
        return self.xs.size(0)

# 展示图像块
def show(x, title=None, cbar=False, figsize=None):
    import matplotlib.pyplot as plt
    plt.figure(figsize=figsize)
    plt.imshow(x, interpolation='nearest', cmap='gray')
    plt.imshow(x, interpolation='nearest')
    if title:
        plt.title(title)
    if cbar:
        plt.colorbar()
    plt.show()

# 数据增强选项
def data_aug(img, mode=0):
    # data augmentation
    if mode == 0:
        return img
    elif mode == 1:
        return np.flipud(img)
    elif mode == 2:
        return np.rot90(img)
    elif mode == 3:
        return np.flipud(np.rot90(img))
    elif mode == 4:
        return np.rot90(img, k=2)
    elif mode == 5:
        return np.flipud(np.rot90(img, k=2))
    elif mode == 6:
        return np.rot90(img, k=3)
    elif mode == 7:
        return np.flipud(np.rot90(img, k=3))

# 生成图像块
def gen_patches(file_name):
    # get multiscale patches from a single image
    img = cv2.imread(file_name, 0)  # 0:gray scale;1: RGB

    # CDnCNN-B使用，CBSD432的图像大小不是180×180，裁剪图像块大小不一样，有报错
    # img = cv2.resize(img, (180, 180), interpolation=cv2.INTER_CUBIC)
    # h, w, c = img.shape
    h, w = img.shape
    patches = []
    for s in scales: # 每个缩放倍数下
        h_scaled, w_scaled = int(h*s), int(w*s)
        # img_scaled = cv2.resize(img, (h_scaled, w_scaled), interpolation=cv2.INTER_CUBIC)
        img_scaled = cv2.resize(img, (w_scaled, h_scaled), interpolation=cv2.INTER_CUBIC)
        print(img_scaled.shape)
        # extract patches, 缩放后按块大小和步长裁剪图像块，并应用随机数据增强
        for i in range(0, h_scaled-patch_size+1, stride):
            for j in range(0, w_scaled-patch_size+1, stride):
                x = img_scaled[i:i+patch_size, j:j+patch_size]
                for k in range(0, aug_times):
                    x_aug = data_aug(x, mode=np.random.randint(0, 8))
                    patches.append(x_aug)
    return patches

# 得到训练集中所有的图像块
def datagenerator(data_dir='data/Train_180', verbose=False):
    # generate clean patches from a dataset
    file_list = glob.glob(data_dir+'/*.*')  # get name list of all .png files, 不一定是png格式，CBSD432是.jpg
    # initrialize
    data = []
    # generate patches
    for i in range(len(file_list)):
        patches = gen_patches(file_list[i])
        for patch in patches:
            data.append(patch) # data列表中每个元素是一个图像块
        if verbose:
            print(str(i+1) + '/' + str(len(file_list)) + ' is done ^_^')

    data = np.array(data, dtype='uint8') # 转成numpy, 灰度为(n,h,w) 或 彩色为（n,h,w,3)
    print(data.shape)
    data = np.expand_dims(data, axis=-1) # (n,h,w,1)，因为网络输入输出通道都是1，直接添加一维为通道数，满足DataLoader的tensor格式
    discard_n = len(data)-len(data)//batch_size*batch_size  # 多余的样本数量
    data = np.delete(data, range(discard_n), axis=0)    # 删除多余的，保证整除batch_size
    print('^_^-training data finished-^_^')
    return data # (n,h,w,1)


if __name__ == '__main__': 

    data = datagenerator(data_dir='data/Train400')
    print(len(data))
    print(data.shape)
    # show(data[0])

#    print('Shape of result = ' + str(res.shape))
#    print('Saving data...')
#    if not os.path.exists(save_dir):
#            os.mkdir(save_dir)
#    np.save(save_dir+'clean_patches.npy', res)
#    print('Done.')       