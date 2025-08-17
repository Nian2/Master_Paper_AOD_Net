import torch
from torchvision.transforms import ToTensor, Normalize
from PIL import Image
from model import AODNetPro


def dehaze_image(image_path, model_path="checkpoints/best.pth"):
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model = AODNetPro().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 图像预处理
    transform = transforms.Compose([
        ToTensor(),
        Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 执行推理
    with torch.no_grad():
        img = Image.open(image_path).convert('RGB')
        input_tensor = transform(img).unsqueeze(0).to(device)
        output = model(input_tensor)

        # 后处理
        output = output.squeeze().cpu().permute(1, 2, 0).numpy()
        output = (output * 0.5 + 0.5) * 255  # 反归一化
        return Image.fromarray(output.astype('uint8'))


if __name__ == "__main__":
    result = dehaze_image("test_image.jpg")
    result.save("dehazed_result.jpg")
