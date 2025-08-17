# `model.py` 文件内容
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
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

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


def generate_depth_map(img_shape, mode='radial'):
    h, w = img_shape[:2]
    y, x = np.indices((h, w))

    if mode == 'radial':
        # 正确分离中心坐标
        center_y, center_x = h // 2, w // 2  # 分解为两个标量

        # 正确计算距离公式
        dist = np.sqrt((x - center_x)*(x - center_x) + (y - center_y) * (y - center_y))
        depth =1-dist / np.max(dist)#1-中心雾气偏浓

    elif mode == 'linear':
        depth = 1 - x / w

    depth = np.clip(depth, 0.1, 1.0)
    return depth

class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(in_channels=12, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv7 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv8 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv9 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv10 = nn.Conv2d(in_channels=12, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.b = 1
        # 双分支结构
        self.branch_h = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)  # 输出雾气厚度h(x)
        )

        self.branch_d = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1),  # 输出场景深度d(x)，后接ReLU保证非负
            nn.ReLU(inplace=True)
        )


    def forward(self, x):
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        cat1 = torch.cat((x1, x2), 1)
        x3 = F.relu(self.conv3(cat1))
        cat2 = torch.cat((x2, x3), 1)
        x4 = F.relu(self.conv4(cat2))
        cat3 = torch.cat((x1, x2, x3, x4), 1)
        result = F.relu(self.conv5(cat3))
        k_x = result[:, :3, :, :]  # 形状为 (batch_size, C_k, height, width)
        t_x = result[:, 3:4, :, :]
        # 输入x的形状为 [batch_size, channels, height, width]
        if k_x.size() != x.size() :
            raise Exception("k, haze image are different size!")
        t_x = torch.sigmoid(t_x)  # 预测雾气厚度h(x)，并限制在0到1之间
        # k_x = F.relu(k_x)
        print("t_x")
        print(t_x)

        # 根据公式还原无雾图像
        J_x = x  / t_x - k_x -1  # 注意这里可能需要进行安全处理，避免除0错误
        # J_x = (x / t_x - ((self.A0 * (1 - t_x))) / t_x).clamp(0, 1)
        print("jx")
        print(J_x)
        # 返回预测结果和去雾后的图像
        return t_x, k_x, J_x

    def compute_loss(self, x, y, h_x_pred, d_x_pred, J_x_pred):
        # x: 输入雾化图像
        # y: 真实无雾图像（用于计算MSE损失）
        # h_x_pred, d_x_pred: 预测的雾气厚度和场景深度
        # J_x_pred: 预测的去雾后图像

        # MSE损失
        print(y.shape)
        radialdepth = generate_depth_map([y.shape[2],y.shape[3]], mode='radial')
        print(radialdepth)
        radialdepth = radialdepth[..., np.newaxis]
        t_x_ori = 1.2 * np.exp(-0.6 * radialdepth)
        t_x_flattened = t_x_ori.squeeze(axis=-1)
        t_x_ori = np.tile(t_x_flattened[np.newaxis, np.newaxis, :, :], (4, 3, 1, 1))
        t_x_ori = torch.tensor(t_x_ori, dtype=torch.float32)
        t_x_ori = t_x_ori.to("cuda")
        print("t_x")
        print(t_x_ori.shape)
        print("h_x")
        print(h_x_pred.shape)
        k_mse_loss = F.mse_loss(J_x_pred, y)
        print(k_mse_loss)
        t_mse_loss=F.mse_loss(h_x_pred,t_x_ori)
        print(t_mse_loss)
        # 物理一致性损失（可选，根据具体实现调整）
        # 这里仅为示例，实际中需要根据物理模型设计更合理的损失
        # phys_consistency_loss = ...

        # 正则化约束




        # 总损失
        total_loss = 0.2 * t_mse_loss + 0.8 * k_mse_loss

        return total_loss

    def train_step(self, x, y, optimizer):
        # 前向传播
        h_x_pred, d_x_pred, J_x_pred = self.forward(x)

        # 计算损失
        loss = self.compute_loss(x, y, h_x_pred, d_x_pred, J_x_pred)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 返回损失值
        return loss.item()

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.state_dict(),
            # 'A0': self.A0,
            # 'beta': self.beta,
            # 'd_led': self.d_led
        }, path)

    # 新增模型加载方法
    @classmethod
    def load_model(cls, path):
        model = cls()
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.A0 = checkpoint['A0']
        model.beta = checkpoint['beta']
        model.d_led = checkpoint['d_led']
        return model

# 超参数设置（示例）
class Config:
    alpha = 0.1  # L1正则化权重
    beta = 0.01  # L2正则化权重及衰减系数初始化（注意与self.beta区分）
    learning_rate = 0.001


# 训练模块增强 -------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=100, device='cuda'):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_psnr = 0
    writer = SummaryWriter()  # TensorBoard记录

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = model.train_step(x, y, optimizer)
            train_loss += loss

        # 验证阶段
        val_metrics = evaluate_model(model, val_loader, device)

        # 保存最佳模型
        if val_metrics['psnr'] > best_psnr:
            best_psnr = val_metrics['psnr']
            model.save_model(f"best_model_epoch{epoch}.pth")

        # 记录指标
        writer.add_scalar('Loss/train', train_loss / len(train_loader), epoch)
        writer.add_scalar('PSNR/val', val_metrics['psnr'], epoch)
        writer.add_scalar('SSIM/val', val_metrics['ssim'], epoch)

        # 打印进度
        print(f"Epoch {epoch + 1}/{epochs} | "
              f"Train Loss: {train_loss / len(train_loader):.4f} | "
              f"Val PSNR: {val_metrics['psnr']:.2f} | "
              f"SSIM: {val_metrics['ssim']:.3f}")


# 评估模块 -----------------------------------------------------
def evaluate_model(model, dataloader, device='cuda'):
    model.eval()
    psnr_values = []
    ssim_values = []
    precision_values = []
    recall_values = []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            _, _, J_x = model(x)

            # 转换为0-255范围
            y_np = (y.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
            J_np = (J_x.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)

            # 计算图像质量指标
            for i in range(y_np.shape[0]):
                psnr_values.append(peak_signal_noise_ratio(y_np[i], J_np[i]))
                ssim_values.append(structural_similarity(y_np[i], J_np[i], multichannel=True,channel_axis=2))

            # 计算精确率/召回率（假设有雾区二值标签）
            # 这里需要真实雾区掩膜，此处仅为示例
            # precision, recall = calculate_precision_recall(h_pred, h_gt)
            # precision_values.extend(precision)
            # recall_values.extend(recall)

    return {
        'psnr': np.mean(psnr_values),
        'ssim': np.mean(ssim_values),
        'precision': np.mean(precision_values) if precision_values else 0,
        'recall': np.mean(recall_values) if recall_values else 0
    }


# 推理模块 -----------------------------------------------------
def inference(model, image_path, output_path, device='cuda'):
    # 图像预处理
    input_tensor = preprocess_image(image_path).to(device)

    # 执行推理
    with torch.no_grad():
        h_map, d_map, output = model(input_tensor.unsqueeze(0))

    # 后处理
    output_image = postprocess_output(output.squeeze())
    h_map_vis = visualize_heatmap(h_map.squeeze())
    d_map_vis = visualize_heatmap(d_map.squeeze())

    # 保存结果
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1).imshow(output_image), plt.title('去雾结果')
    plt.subplot(1, 3, 2).imshow(h_map_vis), plt.title('雾浓度分布')
    plt.subplot(1, 3, 3).imshow(d_map_vis), plt.title('场景深度')
    plt.savefig(output_path)
    plt.close()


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
    return plt.cm.viridis(heatmap / np.max(heatmap))[..., :3]


if __name__ == "__main__":
    # 训练流程
    model = DefogNet().cuda()
    train_loader = get_dataloader("dataset1/train/hazy", "dataset1/train/clear", batch_size=4)  # 初始化数据加载器
    val_loader = get_dataloader("dataset1/val/hazy", "dataset1/val/clear", batch_size=4)
    train_model(model, train_loader, val_loader, epochs=50)

    # 推理示例
    # trained_model = DefogNet.load_model("best_model.pth").cuda()
    # inference(trained_model, "test_image.jpg", "result.png")

    # 生成训练曲线
    # plot_training_curves()

