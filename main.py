import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models  # 确保导入了 models
from torch.optim import AdamW  # AdamW 通常优于 Adam
from torch.optim.lr_scheduler import CosineAnnealingLR  # 引入 Cosine 调度器
from tqdm import tqdm
import os

# import timm  # <<< 移除或注释 timm 库

# 如果支持 GPU，引入混合精度训练模块
if torch.cuda.is_available():
    from torch.cuda.amp import autocast, GradScaler
else:
    # 占位符，使代码在 CPU 上也能运行
    class GradScaler:
        def __init__(self): pass

        def scale(self, loss): return loss

        def step(self, optimizer): optimizer.step()

        def update(self): pass


    def autocast():
        return torch.no_grad()

# --------------------------
# 1. 基础配置
# --------------------------
data_dir = "apple_quality"
train_dir = os.path.join(data_dir, "train")
test_dir = os.path.join(data_dir, "test")

batch_size = 16
class_names = ["优品果", "疤口果", "腐烂苹果", "色斑苹果", "负样本"]
num_classes = len(class_names)

# --- 训练配置 ---
MODEL_NAME = 'resnet18'  # 仅作标记，实际使用 torchvision
num_epochs = 100
PATIENCE = 10
BASE_LR = 3e-4
FEATURE_LR_FACTOR = 0.1
MODEL_SAVE_PATH = "best_apple_quality_v2.pth"
# ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"✅ 模型类别数已设置为: {num_classes} (匹配 class_names)")
print(f"✅ 训练设备: {device}")

# --------------------------
# 2. 数据增强 & 加载 (使用 RandAugment)
# --------------------------

train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop((224, 224)),
    transforms.RandAugment(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    print(f"🔴 错误: 训练或测试目录不存在。请检查 {data_dir} 路径。")

train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
test_ds = datasets.ImageFolder(test_dir, transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)


# --------------------------
# 3. 构建模型（torchvision ResNet18）& 分层学习率设置
# --------------------------
def setup_model_and_optimizer():
    """使用 torchvision 库加载模型，并设置分层学习率优化器。"""

    # === 关键更改：使用 PyTorch 官方 ResNet18 模型和权重 ===
    # PyTorch 2.x+ 推荐使用 weights=models.ResNet18_Weights.IMAGENET1K_V1
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        print("✅ 已成功加载 torchvision 官方 ResNet18 预训练权重。")
    except Exception:
        # 兼容老版本 PyTorch
        model = models.resnet18(pretrained=True)
        print("✅ 已成功加载 torchvision 官方 ResNet18 预训练权重 (旧API)。")

    # 替换并初始化新的全连接层
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    # 1. 冻结所有特征提取层 (ResNet的特征层)
    for param in model.parameters():
        param.requires_grad = False

    # 2. 解冻 FC 层
    model.fc.requires_grad_(True)

    # 3. 设置分层学习率
    param_optimizer = list(model.named_parameters())
    optimizer_grouped_parameters = [
        # FC 层的参数 (使用基础学习率)
        {'params': [p for n, p in param_optimizer if 'fc' in n and p.requires_grad],
         'lr': BASE_LR},
        # 主干网络的参数 (使用较低的学习率进行微调)
        {'params': [p for n, p in param_optimizer if 'fc' not in n and p.requires_grad],
         'lr': BASE_LR * FEATURE_LR_FACTOR}
    ]

    # 4. 解冻所有层以进行微调 (从头开始微调所有层)
    for param in model.parameters():
        param.requires_grad = True

    # 5. 创建优化器和调度器
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=BASE_LR)
    criterion = nn.CrossEntropyLoss()

    # Cosine Annealing 调度器
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    return model, criterion, optimizer, scheduler


# --------------------------
# 4. 评估函数
# --------------------------
def eval_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    test_bar = tqdm(test_loader, desc="Testing", leave=False)

    with torch.no_grad():
        for imgs, labels in test_bar:
            imgs, labels = imgs.to(device), labels.to(device)

            # 使用 autocast 进行混合精度推理
            with autocast():
                preds = model(imgs)

            _, predicted = torch.max(preds, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = correct / total
    print(f"Test Acc: {acc:.4f}")
    return acc


# --------------------------
# 5. 训练函数 (使用 AMP)
# --------------------------
def train_full_model():
    model, criterion, optimizer, scheduler = setup_model_and_optimizer()
    scaler = GradScaler()

    best_acc = 0.0
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0

        print(f"\nEpoch {epoch}/{num_epochs}")
        train_bar = tqdm(train_loader, desc="Training")

        for imgs, labels in train_bar:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()

            # **混合精度训练核心**
            with autocast():
                preds = model(imgs)
                loss = criterion(preds, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            current_lr = optimizer.param_groups[0]['lr']
            train_bar.set_postfix(Loss=loss.item(), LR=current_lr)

        avg_train_loss = total_loss / len(train_loader)
        print(f"Train Loss: {avg_train_loss:.4f}")

        # 评估模型
        current_acc = eval_model(model, test_loader, device)

        # 调度器步骤
        scheduler.step()

        # 检查点和早停逻辑
        if current_acc > best_acc:
            best_acc = current_acc
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"🟢 Test Acc 提升至 {best_acc:.4f}。模型已保存到 {MODEL_SAVE_PATH}")
        else:
            patience_counter += 1
            print(f"🟡 Test Acc 未提升。耐心值: {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print(f"🛑 准确率已连续 {PATIENCE} 个 epoch 未提升，停止训练。")
                break

    print("\n训练结束！")
    print(f"最终最佳测试准确率: {best_acc:.4f}")


# --------------------------
# 6. 开始训练
# --------------------------
if __name__ == "__main__":
    print(f"开始高级优化训练苹果分类模型，设备: {device}…")
    train_full_model()