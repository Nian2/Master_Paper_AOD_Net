import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

def load_and_transform_image(image_path, target_size=(256, 256)):
    """
    加载图像并转换为适合 U-Net 输入的格式。

    参数:
    - image_path: 图像文件的路径。
    - target_size: 目标图像大小 (height, width)。

    返回:
    - 转换后的图像张量，形状为 [1, channels, height, width]。
    """
    # 定义图像转换
    transform = transforms.Compose([
        transforms.Resize(target_size),  # 调整图像大小
        transforms.ToTensor(),  # 转换为 Tensor，并自动将形状从 [H, W, C] 转换为 [C, H, W]
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # 可选：标准化（根据需要调整）
    ])

    # 加载图像
    image = Image.open(image_path).convert('RGB')  # 确保图像是 RGB 格式

    # 应用转换
    image_tensor = transform(image)

    # 添加批次维度
    image_tensor = image_tensor.unsqueeze(0)  # 形状变为 [1, C, H, W]

    return image_tensor


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):  # 输出通道数可以调整为需要的特征维度
        super(UNet, self).__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.encoder1 = conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.encoder4 = conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(512, 1024)

        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = conv_block(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = conv_block(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = conv_block(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = conv_block(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.final_conv(dec1)

# 示例用法
image_path = './dataset1/train/hazy/kvasir_v2__fold_1_train_class_esophagitis_frame_445.jpg '  # 替换为你的图像路径
input_tensor = load_and_transform_image(image_path,target_size=(1024, 1024))

print(input_tensor.shape)  # 输出: torch.Size([1, 3, 256, 256])
# 初始化 U-Net 模型
unet_model = UNet(in_channels=3, out_channels=64)  # 输出通道数可以调整
# 示例输入数据（假设批量大小为1，图像大小为256x256，3通道）
# input_image = torch.randn(1, 3, 256, 256)

# 获取特征
with torch.no_grad():  # 如果你不需要计算梯度
    features = unet_model(input_tensor)

print(features.shape)  # 输出特征图的形状