import torch
from torch.optim import Adam
# from model import AODNetPro
# from dataset import create_dataloader
# from configs import TrainConfig
import torch
import torch.nn as nn
import math



import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
# 训练参数配置
class TrainConfig:
    batch_size = 16       # 训练批次大小
    val_batch_size = 8    # 验证批次大小
    lr = 1e-4            # 初始学习率
    epochs = 100         # 训练轮次
    num_workers = 4      # 数据加载线程数

# 路径配置

    train_hazy = "dataset/train/hazy"    # 训练集有雾图像路径
    train_clear = "dataset/train/clear"  # 训练集无雾图像路径
    val_hazy = "dataset/val/hazy"        # 验证集路径
    val_clear = "dataset/val/clear"
    save_dir = "checkpoints"             # 模型保存路径

class DehazePairDataset(Dataset):
    """有雾/无雾配对数据集加载器"""
    def __init__(self, hazy_dir, clear_dir, augment=True):
        self.hazy_images = sorted([os.path.join(hazy_dir, f) for f in os.listdir(hazy_dir)])
        self.clear_images = sorted([os.path.join(clear_dir, f) for f in os.listdir(clear_dir)])
        # 数据增强配置
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]) if augment else transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.hazy_images)

    def __getitem__(self, idx):
        """返回配对的有雾图和清晰图张量"""
        hazy = Image.open(self.hazy_images[idx]).convert('RGB')
        clear = Image.open(self.clear_images[idx]).convert('RGB')
        return self.transform(hazy), self.transform(clear)

def create_dataloader(config):
    """创建训练和验证数据加载器"""
    train_set = DehazePairDataset(config.train_hazy, config.train_clear)
    val_set = DehazePairDataset(config.val_hazy, config.val_clear, augment=False)
    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                             shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_set, batch_size=config.val_batch_size,
                            shuffle=False, num_workers=2)
    return train_loader, val_loader


class ECAAttention(nn.Module):
    """ECA通道注意力机制，来自论文《ECA-Net》"""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log(channels, 2) + b) / gamma))  # 自适应卷积核计算
        kernel_size = t if t % 2 else t + 1  # 确保卷积核为奇数
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=(kernel_size - 1) // 2)  # 1D卷积
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  # 特征压缩 [B,C,1,1]
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # [B,C,1] → [B,1,C]
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))  # 恢复维度 [B,C,1,1]
        return x * y.expand_as(x)  # 通道加权


class AODNetPro(nn.Module):
    """改进型AOD-Net核心网络"""

    def __init__(self):
        super().__init__()
        # 主干网络组件
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ECAAttention(64),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128)
        )
        # 双预测分支
        self.h_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Linear(1, 128),
            nn.Sigmoid()
        )
        self.d_branch = nn.Conv2d(128, 1, 3, padding=1)

    def forward(self, x):
        features = self.backbone(x)
        h = self.h_branch(features).squeeze()
        d = self.d_branch(features)
        return (x / (h + 1e-7)) - d  # 简化的物理模型


def main():
    # 设备检测与配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    # 初始化模型与数据
    model = AODNetPro().to(device)
    train_loader, val_loader = create_dataloader(TrainConfig)

    # 优化器与损失函数
    optimizer = Adam(model.parameters(), lr=TrainConfig.lr)
    criterion = torch.nn.L1Loss()  # 使用L1损失

    # 训练循环
    for epoch in range(TrainConfig.epochs):
        model.train()
        total_loss = 0.0
        # 训练批次迭代
        for hazy, clear in train_loader:
            hazy, clear = hazy.to(device), clear.to(device)
            optimizer.zero_grad()
            outputs = model(hazy)
            loss = criterion(outputs, clear)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for hazy, clear in val_loader:
                hazy, clear = hazy.to(device), clear.to(device)
                outputs = model(hazy)
                val_loss += criterion(outputs, clear).item()

        # 保存最佳模型
        # if val_loss < best_loss:
        #     torch.save(model.state_dict(), f"{TrainConfig.save_dir}/best.pth")

        # 打印日志
        print(f"Epoch {epoch + 1}/{TrainConfig.epochs} | "
              f"Train Loss: {total_loss / len(train_loader):.4f} | "
              f"Val Loss: {val_loss / len(val_loader):.4f}")


if __name__ == "__main__":
    main()
