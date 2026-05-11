import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import time

# -------------------- 基本配置 --------------------
data_dir = "./dataset"  # 你的数据集根目录
train_dir = os.path.join(data_dir, "train")
val_dir   = os.path.join(data_dir, "val")
batch_size = 32         # 如果显存不足，改为16或8
num_epochs = 30
learning_rate = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# -------------------- 数据预处理 --------------------
# 训练增强
train_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
# 验证不增强
val_transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# -------------------- 加载数据 --------------------
train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
val_dataset   = datasets.ImageFolder(val_dir,   transform=val_transforms)

print("类别映射:", train_dataset.class_to_idx)  # 应显示 {'leak': 0, 'normal': 1}
class_counts = [train_dataset.targets.count(0), train_dataset.targets.count(1)]
print(f"训练集: 泄漏 {class_counts[0]} 张, 正常 {class_counts[1]} 张")

# 类别权重处理（处理不平衡）
class_weights = torch.tensor([1.0 / class_counts[0], 1.0 / class_counts[1]])
class_weights = class_weights / class_weights.sum() * len(class_counts)
print(f"类别权重: {class_weights}")

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

# -------------------- 模型构建 --------------------
def create_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # 浅层冻结
    for name, param in model.named_parameters():
        if "layer4" not in name:
            param.requires_grad = False
    # 输入通道改为1
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # 全连接层替换
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 2)
    )
    return model.to(device)

model = create_model()
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1)

# -------------------- 训练循环 --------------------
best_acc = 0.0
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(num_epochs):
    start = time.time()
    # 训练阶段
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
    train_loss = running_loss / total
    train_acc = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # 验证阶段
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    val_loss = running_loss / total
    val_acc = correct / total
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    scheduler.step(val_loss)
    elapsed = time.time() - start
    print(f"Epoch {epoch+1}/{num_epochs} | Time: {elapsed:.1f}s")
    print(f"  训练 Loss: {train_loss:.4f} Acc: {train_acc:.4f}")
    print(f"  验证 Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_leak_detector.pth")
        print("  *** 保存最佳模型 ***")

print(f"训练完成，最佳验证准确率: {best_acc:.4f}")

# 绘制曲线
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train')
plt.plot(val_losses, label='Val')
plt.legend(); plt.title('Loss')
plt.subplot(1,2,2)
plt.plot(train_accs, label='Train')
plt.plot(val_accs, label='Val')
plt.legend(); plt.title('Accuracy')
plt.savefig('training_curve.png')
plt.show()