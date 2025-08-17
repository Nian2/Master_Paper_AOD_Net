# 导入PyTorch核心库
import torch
import torch.nn as nn
import math
from torch.optim import Adam
from torchvision.transforms import RandomAdjustSharpness
# from pytorch_msssim import SSIM  # 引入结构相似度指标‌:ml-citation{ref="4,6" data="citationList"}
# 添加以下导入语句
from torchvision.transforms import Compose, ToTensor, Normalize
from PIL import Image  # 补充PIL库导入

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os


class PairedFogDataset(Dataset):
    def __init__(self, fog_dir, clear_dir, transform=None):
        """
        fog_dir: 有雾图像目录
        clear_dir: 无雾图像目录（需保持文件名一一对应）
        """
        self.fog_dir = fog_dir
        self.clear_dir = clear_dir
        self.transform = transform
        self.filenames = [f for f in os.listdir(fog_dir) if f.endswith(('.png', '.jpg'))]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fog_path = os.path.join(self.fog_dir, self.filenames[idx])
        clear_path = os.path.join(self.clear_dir, self.filenames[idx])

        fog_img = Image.open(fog_path).convert('RGB')
        clear_img = Image.open(clear_path).convert('RGB')

        if self.transform:
            fog_img = self.transform(fog_img)
            clear_img = self.transform(clear_img)

        return fog_img, clear_img


def get_dataloader(fog_dir, clear_dir, batch_size=4):
    transform = transforms.Compose([
        transforms.ToTensor(),  # 自动将PIL图像转为[0,1]范围的Tensor
        # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 可选标准化
    ])

    dataset = PairedFogDataset(fog_dir, clear_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,  # 加速数据加载
        pin_memory=True  # 启用内存锁页，加速GPU传输
    )
    return dataloader






# 新增ECA注意力模块定义（实现参考论文《ECA-Net》）
class ECAAttention(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = t if t % 2 else t + 1  # 自适应卷积核大小‌:ml-citation{ref="1" data="citationList"}
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size-1)//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  # 通道维度压缩‌:ml-citation{ref="1" data="citationList"}
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)  # 通道注意力加权‌:ml-citation{ref="1" data="citationList"}

# -------------------------- 主干网络模块 --------------------------
class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积模块，包含深度卷积+逐点卷积结构‌:ml-citation{ref="3" data="citationList"}"""

    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel, padding=1,groups=in_ch)  # 分组卷积实现深度分离‌:ml-citation{ref="3" data="citationList"}
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)  # 1x1卷积调整通道数‌:ml-citation{ref="3" data="citationList"}
        self.relu = nn.ReLU()  # 激活函数增强非线性‌:ml-citation{ref="4" data="citationList"}

    def forward(self, x):
        return self.relu(self.pointwise(self.depthwise(x)))  # 顺序执行深度/逐点卷积‌:ml-citation{ref="3" data="citationList"}


class Backbone(nn.Module):
    """特征提取主干网络，包含残差跳跃连接‌:ml-citation{ref="3" data="citationList"}"""

    def __init__(self):
        super().__init__()
        # 四层深度可分离卷积构建特征金字塔‌:ml-citation{ref="3" data="citationList"}
        self.layer1 = nn.Sequential(
            DepthwiseSeparableConv(3, 64),
            nn.BatchNorm2d(64)  # 批归一化加速收敛‌:ml-citation{ref="4" data="citationList"}
        )
        self.layer2 = nn.Sequential(
            DepthwiseSeparableConv(64, 128),
            nn.MaxPool2d(2)  # 下采样提取高层次特征‌:ml-citation{ref="3" data="citationList"}
        )
        self.layer3 = nn.Sequential(
            DepthwiseSeparableConv(128, 256),
            nn.BatchNorm2d(256)
        )
        self.layer4 = nn.Sequential(
            DepthwiseSeparableConv(256, 512),
            nn.MaxPool2d(2)
        )
        self.skip_conv = nn.Conv2d(64, 512, 1)  # 1x1卷积对齐残差维度‌:ml-citation{ref="3" data="citationList"}

    def forward(self, x):
        x1 = self.layer1(x)  # 第一层原始特征‌:ml-citation{ref="3" data="citationList"}
        x2 = self.layer2(x1)  # 第二层下采样特征
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)


        print("Shape of x4:", x4.shape)
        print("Shape of self.skip_conv(x1):", self.skip_conv(x1).shape)
        self.skip_pool = nn.AdaptiveAvgPool2d((256, 256))
        skip_conv=self.skip_conv(x1)
        return x4 + self.skip_pool(skip_conv)


        # return x4 + self.skip_conv(x1)  # 残差连接融合多尺度特征‌:ml-citation{ref="3" data="citationList"}


# -------------------------- 双分支预测模块 --------------------------
class DualBranch(nn.Module):
    """双分支联合预测模块，输出h(x)和d(x)‌:ml-citation{ref="4,6" data="citationList"}"""

    def __init__(self):
        super().__init__()
        # 雾气厚度分支（全连接+Sigmoid归一化）‌:ml-citation{ref="6,7" data="citationList"}
        self.h_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化压缩空间维度‌:ml-citation{ref="4" data="citationList"}
            nn.Flatten(),  # 展平为向量
            nn.Linear(512, 256),  # 全连接层特征变换‌:ml-citation{ref="6" data="citationList"}
            nn.Linear(256, 1),  # 输出单通道参数
            nn.Sigmoid()  # 归一化到[0,1]范围‌:ml-citation{ref="6,7" data="citationList"}
        )
        # 场景深度分支（空洞卷积扩大感受野）‌:ml-citation{ref="4" data="citationList"}
        self.d_branch = nn.Sequential(
            nn.Conv2d(512, 256, 3, dilation=2, padding=2),  # 空洞率2的空洞卷积
            nn.ReLU(),  # 非线性激活
            nn.Conv2d(256, 1, 1)  # 1x1卷积输出深度图
        )
        self.eca = ECAAttention(512)  # ECA通道注意力机制‌:ml-citation{ref="4" data="citationList"}

    def forward(self, x):
        x = self.eca(x)  # 注意力特征加权‌:ml-citation{ref="4" data="citationList"}
        h = self.h_branch(x)  # 预测h(x)‌:ml-citation{ref="6,7" data="citationList"}
        d = self.d_branch(x)  # 预测d(x)‌:ml-citation{ref="4" data="citationList"}
        return h, d


# -------------------------- 物理模型融合层 --------------------------
class PhysicsFusion(nn.Module):
    """物理模型融合层，实现公式$J(x)=I(x)/t(x) - A(x)(1/t(x)-1)$‌:ml-citation{ref="1,2" data="citationList"}"""

    def __init__(self, beta=0.1):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(beta))  # 可学习散射系数‌:ml-citation{ref="1" data="citationList"}

    def forward(self, I, h, d):
        print("Shape of I:", I.shape)
        print("Shape of h:", h.shape)
        print("Shape of d:", d.shape)
        t = torch.exp(-self.beta * (d + h))  # 计算透射率t(x)‌:ml-citation{ref="1,2" data="citationList"}
        A = I.mean(dim=1, keepdim=True)  # 动态估计大气光A(x)‌:ml-citation{ref="6" data="citationList"}
        J = (I / t) - A * (1 / t - 1)  # 大气散射模型重构‌:ml-citation{ref="1,2" data="citationList"}
        return torch.clamp(J, 0, 1)  # 限制输出在[0,1]范围‌:ml-citation{ref="4" data="citationList"}


# -------------------------- 完整网络结构 --------------------------
class AODNetPro(nn.Module):
    """改进型AOD-Net整体架构‌:ml-citation{ref="4,6" data="citationList"}"""

    def __init__(self):
        super().__init__()
        self.backbone = Backbone()  # 特征提取主干
        self.branches = DualBranch()  # 双预测分支
        self.fusion = PhysicsFusion()  # 物理融合层

    def forward(self, x):
        features = self.backbone(x)  # 提取特征‌:ml-citation{ref="3" data="citationList"}
        h, d = self.branches(features)  # 双分支预测‌:ml-citation{ref="4,6" data="citationList"}
        return self.fusion(x, h, d)  # 物理模型重建‌:ml-citation{ref="1,2" data="citationList"}


# -------------------------- 混合损失函数 --------------------------
class HybridLoss(nn.Module):
    """复合损失函数（SSIM+MSE+TV正则）‌:ml-citation{ref="4,6" data="citationList"}"""

    def __init__(self):
        super().__init__()
        # self.ssim = SSIM(data_range=1.0, size_average=True)  # 结构相似度指标‌:ml-citation{ref="4,6" data="citationList"}
        self.mse = nn.MSELoss()  # 均方误差
        self.tv = lambda x: torch.sum(
            torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))  # 总变差正则项‌:ml-citation{ref="4" data="citationList"}

    def forward(self, pred, target, h):
        ssim_loss = 1 - self.ssim(pred, target)  # SSIM损失项‌:ml-citation{ref="4,6" data="citationList"}
        mse_loss = self.mse(pred, target)  # MSE像素级损失‌:ml-citation{ref="6" data="citationList"}
        tv_loss = self.tv(h) * 0.0001  # 正则化系数0.0001‌:ml-citation{ref="4" data="citationList"}
        return 0.7 * ssim_loss + 0.3 * mse_loss + tv_loss  # 加权组合‌:ml-citation{ref="4,6" data="citationList"}


# -------------------------- 训练流程 --------------------------
# def train(model, dataloader, epochs=100):
#     """训练函数，使用Adam优化器‌:ml-citation{ref="4" data="citationList"}"""
#     opt = Adam(model.parameters(), lr=1e-4)  # 学习率1e-4‌:ml-citation{ref="4" data="citationList"}
#     criterion = HybridLoss()  # 初始化损失函数
#
#     for epoch in range(epochs):
#         for img, target in dataloader:  # 加载配对数据集‌:ml-citation{ref="4,6" data="citationList"}
#             opt.zero_grad()  # 梯度清零
#             output = model(img)  # 前向传播
#             h = model.branches.h_branch(model.backbone(img))  # 获取h(x)预测值‌:ml-citation{ref="6" data="citationList"}
#             loss = criterion(output, target, h)  # 计算复合损失‌:ml-citation{ref="4,6" data="citationList"}
#             loss.backward()  # 反向传播
#             opt.step()  # 参数更新




def train(model, dataloader, epochs=100):
    # 检测可用设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 将模型转移到GPU
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = HybridLoss().to(device)  # 确保损失函数在相同设备

    for epoch in range(epochs):
        for img, target in dataloader:
            # 将数据转移到GPU
            img = img.to(device, non_blocking=True)  # non_blocking加速传输
            target = target.to(device, non_blocking=True)

            opt.zero_grad()
            output = model(img)
            h = model.branches.h_branch(model.backbone(img))
            loss = criterion(output, target, h)
            loss.backward()
            opt.step()

        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")




# -------------------------- 推理部署 --------------------------
def infer(model, img_path):
    """推理函数，输入单张图像输出去雾结果‌:ml-citation{ref="4" data="citationList"}"""
    transform = Compose([ToTensor(), Normalize(0.5, 0.5)])  # 图像预处理‌:ml-citation{ref="4" data="citationList"}
    img = transform(Image.open(img_path)).unsqueeze(0)  # 加载并标准化
    with torch.no_grad():
        output = model(img)  # 无梯度推理模式‌:ml-citation{ref="4" data="citationList"}
    return output.squeeze().permute(1, 2, 0).numpy()  # 转换为numpy数组输出‌:ml-citation{ref="4" data="citationList"}

if __name__ == "__main__":
    model=AODNetPro()
    train(model,get_dataloader("dataset/train/hazy", "dataset/train/clear", batch_size=2))