import torch.nn as nn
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

class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(in_channels=12, out_channels=3, kernel_size=3, stride=1, padding=1)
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

        # # 用于计算大气光A(x)和透射率t(x)的参数
        # self.A0 = nn.Parameter(torch.tensor([1.0]))  # LED光源光强，可训练
        # self.beta = nn.Parameter(torch.tensor([0.7]))  # 衰减系数，可训练
        # self.d_led = nn.Parameter(torch.tensor([0.005]))  # 内窥镜镜头与光源的距离，可训练（单位根据实际情况确定）
        #
        # # 初始化权重（可选）
        # for m in self.modules():
        #     if isinstance(m, nn.Conv2d):
        #         nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        #         if m.bias is not None:
        #             nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        cat1 = torch.cat((x1, x2), 1)
        x3 = F.relu(self.conv3(cat1))
        cat2 = torch.cat((x2, x3), 1)
        x4 = F.relu(self.conv4(cat2))
        cat3 = torch.cat((x1, x2, x3, x4), 1)
        k_x = F.relu(self.conv5(cat3))

        x5 = F.relu(self.conv6(x))
        x6 = F.relu(self.conv7(x5))
        cat4 = torch.cat((x5, x6), 1)
        x7 = F.relu(self.conv8(cat4))
        cat5 = torch.cat((x6, x7), 1)
        x8 = F.relu(self.conv9(cat5))
        cat6 = torch.cat((x5, x6, x7, x8), 1)
        t_x = F.relu(self.conv10(cat6))

        # 输入x的形状为 [batch_size, channels, height, width]
        if k_x.size() != x.size() or t_x.size() != x.size():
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
#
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
#
#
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
#         output = k * x - k + self.b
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
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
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
            J_x = model(x)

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
    return plt.cm.viridis(heatmap / np.max(heatmap))[..., :3]


if __name__ == "__main__":
    # 训练流程
    model = DefogNet().cuda()
    train_loader = get_dataloader("dataset1/train/hazy", "dataset1/train/clear", batch_size=2)  # 初始化数据加载器
    val_loader = get_dataloader("dataset1/val/hazy", "dataset1/val/clear", batch_size=2)
    train_model(model, train_loader, val_loader, epochs=50)

    # 推理示例
    # trained_model = DefogNet.load_model("best_model.pth").cuda()
    # inference(trained_model, "test_image.jpg", "result.png")

    # 生成训练曲线
    # plot_training_curves()
