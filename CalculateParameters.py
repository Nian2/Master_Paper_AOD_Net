import torch
import torch.nn as nn
from torchsummary import summary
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


class ClippedReLU(nn.Module):
    def __init__(self, max_value=1.0):
        super(ClippedReLU, self).__init__()
        self.max_value = max_value

    def forward(self, x):
        return torch.clamp(torch.relu(x), max=self.max_value)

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


def visualize_io(input_img, gt_thickness, pred_thickness):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(input_img)
    axs[0].set_title("Input Foggy Image")

    axs[1].imshow(gt_thickness, cmap='viridis')
    axs[1].set_title("Ground Truth Thickness")

    axs[2].imshow(pred_thickness, cmap='viridis')
    axs[2].set_title("Predicted Thickness")
    plt.show()

def visualize_features(feature_map):
    # feature_map: [B, C, H, W]
    grid = vutils.make_grid(feature_map[:4], nrow=2, normalize=True, range=(-1, 1))
    plt.imshow(grid.permute(1, 2, 0))
    plt.title("Feature Maps")
    plt.axis('off')
    plt.show()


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


class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3,
                         stride=1, padding=1, groups=in_ch),
                nn.Conv2d(in_ch, out_ch, kernel_size=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )


        self.encoder1 = conv_block(3, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = conv_block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = conv_block(32, 64)
        self.pool3 = nn.MaxPool2d(2)
        # self.encoder4 = conv_block(64, 128)
        # self.pool4 = nn.MaxPool2d(2)

        # self.bottleneck = conv_block(128, 256)
        self.bottleneck = conv_block(64, 128)

        # self.upconv4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        # self.decoder4 = conv_block(256, 128)
        self.upconv3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder3 = conv_block(128, 64)
        self.upconv2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder2 = conv_block(64, 32)
        self.upconv1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.decoder1 = conv_block(32, 16)

        self.final_conv = nn.Conv2d(16, 3, kernel_size=1)


        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(in_channels=15, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.crelu= ClippedReLU(max_value=1)
        self.selayer=SELayer(16)
        self.b = 1

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        # enc4 = self.encoder4(self.pool3(enc3))

        # bottleneck = self.bottleneck(self.pool4(enc4))
        bottleneck = self.bottleneck(self.pool3(enc3))
        # dec4 = self.upconv4(bottleneck)
        # dec4 = torch.cat((dec4, enc4), dim=1)
        # dec4 = self.decoder4(dec4)

        # dec3 = self.upconv3(dec4)
        dec3=self.upconv3(bottleneck)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        sel = self.selayer(dec1)
        unetfinal=self.final_conv(sel)

        AODinput=torch.concat((x,unetfinal),1)

        x1 = self.crelu(self.conv1(x))
        x2 = self.crelu(self.conv2(x1))
        cat1 = torch.cat((x1, x2), 1)
        x3 = self.crelu(self.conv3(cat1))
        cat2 = torch.cat((x2, x3), 1)
        x4 = self.crelu(self.conv4(cat2))
        cat3 = torch.cat((x1, x2, x3, x4,unetfinal), 1)
        k = self.crelu(self.conv5(cat3))

        if k.size() != x.size():
            raise Exception("k, haze image are different size!")

        output = k * x

        return F.relu(output)
# 实例化模型
model = DefogNet().to('cuda')
# 计算参数量
summary(model, input_size=(3, 1024, 1024))  # 输入尺寸需匹配模型要求

# 如果只需要总参数量（不打印详细结构）
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")