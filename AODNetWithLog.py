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

import torchvision.utils as vutils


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
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, stride=1, padding=3)
        self.conv5 = nn.Conv2d(in_channels=12, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.layer=self.conv5
        self.b = 1

    def forward(self, x):
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        cat1 = torch.cat((x1, x2), 1)
        x3 = F.relu(self.conv3(cat1))
        cat2 = torch.cat((x2, x3), 1)
        x4 = F.relu(self.conv4(cat2))
        cat3 = torch.cat((x1, x2, x3, x4), 1)
        k = F.relu(self.layer(cat3))

        if k.size() != x.size():
            raise Exception("k, haze image are different size!")

        output = k * x - k + self.b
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


def train_model(model, train_loader, val_loader, epochs=100, device='cuda', save_features=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_psnr = 0
    writer = SummaryWriter('logs')  # TensorBoard记录

    # 注册钩子函数以提取中间特征图（如果需要）
    feature_maps = []  # 用于存储中间特征图（可选）
    def feature_hook(module, input, output):
        if save_features:  # 仅在启用特征保存时存储
            feature_maps.append(output.detach().cpu())  # 保存到CPU避免显存占用

    # 假设模型中有一个特定的卷积层需要监控，例如 model.layer1[-1]
    target_layer = model.layer  # 替换为你希望监控的层，例如 model.layer1[-1]
    if target_layer:
        hook_handle = target_layer.register_forward_hook(feature_hook)
    else:
        hook_handle = None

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

        # 可视化输入输出对比
        if epoch % 10 == 0:  # 每10个epoch可视化一次
            with torch.no_grad():
                sample_x, sample_y = next(iter(val_loader))  # 从验证集中取一个样本
                sample_x, sample_y = sample_x.to(device), sample_y.to(device)
                pred_y = model(sample_x)  # 前向传播获取预测

                # 转移到CPU并转换为numpy
                sample_x = sample_x.cpu().numpy().transpose(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
                sample_y = sample_y.cpu().numpy().transpose(0, 2, 3, 1) # 假设厚度图是单通道
                pred_y = pred_y.cpu().numpy().transpose(0, 2, 3, 1)

                # 可视化
                for i in range(min(4, sample_x.shape[0])):  # 最多可视化4个样本
                    plt.figure(figsize=(12, 4))
                    plt.subplot(1, 3, 1)
                    plt.imshow(sample_x[i])
                    plt.title("Input Image")
                    plt.axis('off')

                    plt.subplot(1, 3, 2)
                    plt.imshow(sample_y[i], cmap='viridis')
                    plt.title("Ground Truth Thickness")
                    plt.colorbar()
                    plt.axis('off')

                    plt.subplot(1, 3, 3)
                    plt.imshow(pred_y[i], cmap='viridis')
                    plt.title("Predicted Thickness")
                    plt.colorbar()
                    plt.axis('off')

                    plt.tight_layout()
                    plt.show()

        # 可视化中间特征图（如果启用）
        if save_features and feature_maps:
            for i, fm in enumerate(feature_maps[:4]):  # 最多可视化4个特征图
                grid = vutils.make_grid(fm[:4], nrow=2, normalize=True)
                writer.add_image(f'Feature Maps/Epoch{epoch}_Sample{i}', grid, global_step=epoch)
            feature_maps.clear()  # 清空以避免内存占用

        # 记录指标
        writer.add_scalar('Loss/train', train_loss / len(train_loader), epoch)
        writer.add_scalar('PSNR/val', val_metrics['psnr'], epoch)
        writer.add_scalar('SSIM/val', val_metrics['ssim'], epoch)

        # 打印进度
        print(f"Epoch {epoch + 1}/{epochs} | "
              f"Train Loss: {train_loss / len(train_loader):.4f} | "
              f"Val PSNR: {val_metrics['psnr']:.2f} | "
              f"SSIM: {val_metrics['ssim']:.3f}")

    # 移除钩子
    if hook_handle:
        hook_handle.remove()

    writer.close()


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
    train_model(model, train_loader, val_loader, epochs=50,save_features=True)

    # 推理示例
    # trained_model = DefogNet.load_model("best_model.pth").cuda()
    # inference(trained_model, "test_image.jpg", "result.png")

    # 生成训练曲线
    # plot_training_curves()
