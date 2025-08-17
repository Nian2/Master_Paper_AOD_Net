import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为 SimHei
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号


class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积块"""

    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        # 深度卷积（逐通道卷积）
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,  # 关键参数
            bias=False
        )
        self.bn_depth = nn.BatchNorm2d(in_channels)

        # 逐点卷积（1x1卷积）
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn_point = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.leaky_relu(self.bn_depth(self.depthwise(x)), 0.1)
        x = F.leaky_relu(self.bn_point(self.pointwise(x)), 0.1)
        return x


class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()
        # 初始卷积保持标准卷积（1x1卷积不推荐深度分离）
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(3)

        # 主要卷积层替换为深度可分离结构
        self.conv2 = nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(3)
        self.conv3 = nn.Conv2d(6, 3, kernel_size=5, padding=2, bias=False)
        self.bn3 = nn.BatchNorm2d(3)
        self.conv4 = DepthwiseSeparableConv(6, 3, kernel_size=7, padding=3)
        self.conv5 = DepthwiseSeparableConv(12, 3, kernel_size=3, padding=1)


        # 注意力模块
        self.se = SELayer(12)

        # 可学习偏置参数
        self.b = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # 第一层
        x1 = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)

        # 第二层 + 残差
        x2 = F.leaky_relu(self.bn2(self.conv2(x1)), 0.1)
        x2 = x2 + x1  # 残差连接

        # 特征拼接与第三层
        cat1 = torch.cat((x1, x2), 1)
        x3 = F.leaky_relu(self.bn3(self.conv3(cat1)), 0.1)
        x3 = x3 + x2  # 残差连接

        # 特征拼接与第四层
        cat2 = torch.cat((x2, x3), 1)
        x4 = self.conv4(cat2)
        x4 = x4 + x3  # 残差

        # 最终拼接 + 注意力
        cat3 = torch.cat((x1, x2, x3, x4), 1)
        cat3 = self.se(cat3)  # 通道注意力

        # 最终卷积
        k = self.conv5(cat3)

        # 输出计算
        if k.size() != x.size():
            raise ValueError("k与输入x的尺寸不匹配")
        output = k * x - k + self.b
        return F.relu(output)

# class SELayer(nn.Module):
#     def __init__(self, channel, reduction=4):
#         super(SELayer, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.fc = nn.Sequential(
#             nn.Linear(channel, channel // reduction),
#             nn.ReLU(inplace=True),
#             nn.Linear(channel // reduction, channel),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         b, c, _, _ = x.size()
#         y = self.avg_pool(x).view(b, c)
#         y = self.fc(y).view(b, c, 1, 1)
#         return x * y


# class DefogNet(nn.Module):
#     def __init__(self):
#         super(DefogNet, self).__init__()
#         # 卷积层定义（无偏置，后续接BN）
#         self.conv1 = nn.Conv2d(3, 3, kernel_size=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(3)
#
#         self.conv2 = nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(3)
#
#         self.conv3 = nn.Conv2d(6, 3, kernel_size=5, padding=2, bias=False)
#         self.bn3 = nn.BatchNorm2d(3)
#
#         self.conv4 = nn.Conv2d(6, 3, kernel_size=7, padding=3, bias=False)
#         self.bn4 = nn.BatchNorm2d(3)
#
#         self.conv5 = nn.Conv2d(12, 3, kernel_size=3, padding=1, bias=False)
#         self.bn5 = nn.BatchNorm2d(3)
#
#         # 注意力模块
#         self.se = SELayer(12)
#
#         # 可学习偏置参数
#         self.b = nn.Parameter(torch.ones(1))
#
#     def forward(self, x):
#         # 第一层
#         x1 = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)
#
#         # 第二层 + 残差连接
#         x2 = F.leaky_relu(self.bn2(self.conv2(x1)), 0.1)
#         x2 = x2 + x1  # 残差连接
#
#         # 特征拼接与第三层
#         cat1 = torch.cat((x1, x2), 1)
#         x3 = F.leaky_relu(self.bn3(self.conv3(cat1)), 0.1)
#         x3 = x3 + x2  # 残差连接
#
#         # 特征拼接与第四层
#         cat2 = torch.cat((x2, x3), 1)
#         x4 = F.leaky_relu(self.bn4(self.conv4(cat2)), 0.1)
#         x4 = x4 + x3  # 残差连接
#
#         # 最终拼接 + 注意力
#         cat3 = torch.cat((x1, x2, x3, x4), 1)
#         cat3 = self.se(cat3)  # 通道注意力
#
#         # 最终卷积
#         k = F.leaky_relu(self.bn5(self.conv5(cat3)), 0.1)
#
#         # 输出计算
#         if k.size() != x.size():
#             raise ValueError("k与输入x的尺寸不匹配")
#         output = k * x-k+self.b
#         return F.relu(output)

# class DefogNet(nn.Module):
#     def __init__(self):
#         super(DefogNet, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
#         self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
#         self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
#         self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
#         self.conv5 = nn.Conv2d(in_channels=12, out_channels=3, kernel_size=3, stride=1, padding=1)
#         self.b = 1
#
#     def forward(self, x):
#         x1 = F.relu(self.conv1(x))
#         x2 = F.relu(self.conv2(x1))
#         cat1 = torch.cat((x1, x2), 1)
#         x3 = F.relu(self.conv3(cat1))
#         cat2 = torch.cat((x2, x3), 1)
#         x4 = F.relu(self.conv4(cat2))
#         cat3 = torch.cat((x1, x2, x3, x4), 1)
#         k = F.relu(self.conv5(cat3))
#
#         if k.size() != x.size():
#             raise Exception("k, haze image are different size!")
#
#         output = k * x #- k + self.b
#         return F.relu(output)


    def train_step(self, x, y, optimizer):
        # 前向传播
        J_x_pred = self.forward(x)
        criterion = torch.nn.MSELoss().to("cuda")
        # 计算损失
        loss = criterion(y, J_x_pred)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 返回损失值
        return loss.item()

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.state_dict(),
        }, path)

    # 新增模型加载方法
    @classmethod
    def load_model(cls, path):
        model = cls()
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model


def inference(model, image_path, output_path, device='cuda'):
    # 图像预处理
    input_tensor = preprocess_image(image_path).to(device)

    # 执行推理
    with torch.no_grad():
        output = model(input_tensor.unsqueeze(0))

    # 后处理
    output_image = postprocess_output(output.squeeze())

    # 保存结果
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1).imshow(output_image), plt.title('去雾结果')
    plt.savefig(output_path)
    plt.close()
    output_image=cv2.cvtColor(output_image,cv2.COLOR_RGB2BGR)
    cv2.imshow(" sd",output_image)
    cv2.waitKey(0)

# 可视化工具函数 ----------------------------------------------
# def plot_training_curves(log_path):
#     # 从TensorBoard日志读取数据生成曲线图
#     # 实际应用中建议直接使用TensorBoard查看
#     fig, ax = plt.subplots(2, 1, figsize=(10, 8))
#
#     # 绘制损失曲线
#     ax.plot(train_losses, label='Train Loss')
#     ax.set_ylabel('Loss')
#     ax.legend()
#
#     # 绘制质量指标
#     ax.plot(val_psnr, label='PSNR')
#     ax.plot(val_ssim, label='SSIM')
#     ax.set_ylabel('Metric Value')
#     ax.legend()
#
#     plt.savefig('training_metrics.png')
#     plt.close()


# 辅助函数 ----------------------------------------------------
def preprocess_image(image_path):
    # 实现图像加载、归一化、Tensor转换等
    # 返回形状为 [C, H, W] 的Tensor
    transform = transforms.Compose([
        transforms.ToTensor(),  # 自动将PIL图像转为[0,1]范围的Tensor
        # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 可选标准化
    ])
    test_img = Image.open(image_path).convert('RGB')

    if transform:
        test_img = transform(test_img)
    return test_img


def postprocess_output(tensor):
    # 将模型输出转换为0-255范围的图像
    return (tensor.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)


def visualize_heatmap(tensor):
    # 可视化单通道特征图
    heatmap = tensor.cpu().numpy()
    print(heatmap.shape)
    print(np.max(heatmap))
    return plt.cm.viridis(heatmap / np.max(heatmap))[..., :3]

if __name__ == "__main__":
    trained_model = DefogNet.load_model("best_model_epoch37.pth").cuda()
    inference(trained_model, "dataset1/train/hazy/kvasir_v2__fold_1_train_class_esophagitis_frame_445.jpg", "result.png")