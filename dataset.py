import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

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
