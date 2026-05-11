import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# ---------- 配置 ----------
model_path = "best_leak_detector.pth"
test_folder = "dataset/test/normal" # 改成你的测试图片文件夹路径，例如 "dataset/test/leak"

# ---------- 加载模型 ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# ---------- 图像预处理 ----------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ---------- 预测单张图片 ----------
def predict(image_path):
    img = Image.open(image_path)
    img_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.softmax(output, dim=1)
        pred_class = torch.argmax(prob, dim=1).item()
    leak_prob = prob[0][0].item()  # 类别0=leak
    normal_prob = prob[0][1].item()  # 类别1=normal
    label = "🔴 泄漏" if pred_class == 0 else "🟢 正常"
    print(f"  {os.path.basename(image_path)} → {label}")
    print(f"    泄漏概率: {leak_prob:.4f}  |  正常概率: {normal_prob:.4f}")

# ---------- 测试：选几张图片 ----------
# 方式1：手动测试一张图（改下面路径）
# predict("dataset/train/leak/bubble_0.5mm.png")

# 方式2：批量测试一个文件夹
if test_folder and os.path.exists(test_folder):
    print(f"测试文件夹: {test_folder}")
    for fname in sorted(os.listdir(test_folder))[:10]:  # 最多测10张
        if fname.endswith(('.png', '.jpg', '.jpeg')):
            predict(os.path.join(test_folder, fname))
else:
    print("手动测试模式：请取消 predict() 那行的注释，填入图片路径来测试")