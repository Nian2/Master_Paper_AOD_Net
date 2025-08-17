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
