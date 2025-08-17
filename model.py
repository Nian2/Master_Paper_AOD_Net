import torch
import torch.nn as nn
import math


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
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self.d_branch = nn.Conv2d(128, 1, 3, padding=1)

    def forward(self, x):
        features = self.backbone(x)
        h = self.h_branch(features).squeeze()
        d = self.d_branch(features)
        return (x / (h + 1e-7)) - d  # 简化的物理模型
