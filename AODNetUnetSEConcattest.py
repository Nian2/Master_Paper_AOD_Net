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

class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()


        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.encoder1 = conv_block(3, 64)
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

        self.final_conv = nn.Conv2d(64, 3, kernel_size=1)


        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(in_channels=15, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.crelu= ClippedReLU(max_value=1)
        self.selayer=SELayer(64)
        self.b = 1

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
    filename = os.path.basename(image_path)
    dst_dir="./results/AODNetUnetSeConcat/"
    dst_path = os.path.join(dst_dir, filename)
    # 写入图片
    cv2.imwrite(dst_path, output_image)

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
    trained_model = DefogNet.load_model("best_model_epochUnetSEConcatBigtrain1.pth").cuda()
    inference(trained_model, "1.jpg", "result.png")#dataset1/train/hazy/kvasir_v2__fold_1_train_class_esophagitis_frame_448.jpg