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
import cv2
from torch.utils.tensorboard import SummaryWriter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为 SimHei
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

class DefogNet(nn.Module):
    def __init__(self):
        super(DefogNet, self).__init__()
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

        # 用于计算大气光A(x)和透射率t(x)的参数
        self.A0 = nn.Parameter(torch.tensor([1.0]))  # LED光源光强，可训练
        self.beta = nn.Parameter(torch.tensor([0.7]))  # 衰减系数，可训练
        self.d_led = nn.Parameter(torch.tensor([0.005]))  # 内窥镜镜头与光源的距离，可训练（单位根据实际情况确定）

        # 初始化权重（可选）
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 输入x的形状为 [batch_size, channels, height, width]
        h_x = torch.sigmoid(self.branch_h(x))  # 预测雾气厚度h(x)，并限制在0到1之间
        d_x = self.branch_d(x)  # 预测场景深度d(x)，保证非负

        # 计算大气光A(x)
        A_x = self.A0 / (d_x*d_x + self.d_led *self.d_led)  # 注意d_led是常数，这里为了维度匹配进行了广播

        # 计算透射率t(x)
        t_x = torch.exp(-self.beta * h_x)
        t_x = torch.clamp(t_x, min=1e-3)
        # 根据公式还原无雾图像
        J_x = (x - A_x) / t_x + A_x  # 注意这里可能需要进行安全处理，避免除0错误J_x = (x - A_x) / t_x + A_x
        # J_x=x/t_x-((self.A0*(1-t_x)))/t_x.clamp(0, 1)   #+self.A0*self.d_led-self.A0*self.d_led*self.d_led/d_x
        # 返回预测结果和去雾后的图像
        return t_x, A_x, J_x

    def compute_loss(self, x, y, h_x_pred, d_x_pred, J_x_pred):
        # x: 输入雾化图像
        # y: 真实无雾图像（用于计算MSE损失）
        # h_x_pred, d_x_pred: 预测的雾气厚度和场景深度
        # J_x_pred: 预测的去雾后图像

        # MSE损失
        mse_loss = F.mse_loss(J_x_pred, y)

        # 物理一致性损失（可选，根据具体实现调整）
        # 这里仅为示例，实际中需要根据物理模型设计更合理的损失
        # phys_consistency_loss = ...

        # 正则化约束
        h_x_smoothness = torch.mean(torch.abs(h_x_pred[:, :, :, :-1] - h_x_pred[:, :, :, 1:])) + \
                         torch.mean(torch.abs(h_x_pred[:, :, :-1, :] - h_x_pred[:, :, 1:, :]))
        l1_reg = torch.mean(torch.abs(d_x_pred))  # L1正则化（示例）
        l2_reg = torch.mean(d_x_pred ** 2)  # L2正则化（示例）

        reg_loss = 0.1 * h_x_smoothness + 0.01 * (l1_reg + l2_reg)

        # 总损失
        total_loss = mse_loss #+ reg_loss  # 如果有物理一致性损失，则加上该损失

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
            'A0': self.A0,
            'beta': self.beta,
            'd_led': self.d_led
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



def inference(model, image_path, output_path, device='cuda'):
    # 图像预处理
    input_tensor = preprocess_image(image_path).to(device)

    # 执行推理
    with torch.no_grad():
        h_map, d_map, output = model(input_tensor.unsqueeze(0))
    print (h_map.min())
    print (d_map.min())
    output =(output - d_map) / h_map + d_map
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
    output_image = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)
    cv2.imshow(" sd", output_image)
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
    trained_model = DefogNet.load_model("best_model_epochORI.pth").cuda()
    inference(trained_model, "dataset1/train/hazy/kvasir_v2__fold_1_train_class_esophagitis_frame_445.jpg", "result.png")