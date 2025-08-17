import torch
print(torch.__version__)          # 应输出 "2.6.0+cu121"
print(torch.cuda.is_available())  # 返回 True 表示 GPU 可用
print(torch.version.cuda)         # 应显示 CUDA 版本（如 12.1）
