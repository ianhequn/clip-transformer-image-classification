from pathlib import Path
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from dataset import build_dataloaders

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "clip_openai"))

import clip


# =========================
# 1. 一些基础设置
# =========================

SEED = 42
BATCH_SIZE = 8          # 办公本，先保守一点
EPOCHS = 5              # 第一版先跑5轮，后面再加
LR = 1e-3
NUM_WORKERS = 0        

torch.manual_seed(SEED)

DATASET_DIR = ROOT / "dataset2"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
CKPT_DIR = OUTPUT_DIR / "checkpoints"

FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# 2. 设备
# =========================

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# =========================
# 3. 加载 CLIP
# =========================

clip_model, preprocess = clip.load("ViT-B/32", device=device)

# 冻结 CLIP 主体
for param in clip_model.parameters():
    param.requires_grad = False

clip_model.eval()


# =========================
# 4. 构建 DataLoader
# =========================

train_loader, test_loader, label2idx, idx2label = build_dataloaders(
    dataset_dir=str(DATASET_DIR),
    train_transform=preprocess,
    test_transform=preprocess,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

num_classes = len(label2idx)
print("num_classes =", num_classes)
print("label2idx =", label2idx)


# =========================
# 5. 定义 MLP 分类头
# =========================

class MLPClassifier(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)


classifier = MLPClassifier(
    input_dim=512,
    hidden_dim=256,
    num_classes=num_classes
).to(device)


# =========================
# 6. 损失函数和优化器
# =========================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(classifier.parameters(), lr=LR)


# =========================
# 7. 训练与评估函数
# =========================

def train_one_epoch():
    classifier.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        # CLIP 特征提取不需要梯度
        with torch.no_grad():
            features = clip_model.encode_image(images).float()
            features = features / features.norm(dim=-1, keepdim=True)

        logits = classifier(features)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc


@torch.no_grad()
def evaluate():
    classifier.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        features = clip_model.encode_image(images).float()
        features = features / features.norm(dim=-1, keepdim=True)

        logits = classifier(features)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc, all_labels, all_preds


# =========================
# 8. 主训练流程
# =========================

train_losses = []
train_accs = []
test_losses = []
test_accs = []

best_acc = 0.0
best_labels = None
best_preds = None

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch()
    test_loss, test_acc, all_labels, all_preds = evaluate()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
        f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
    )

    if test_acc > best_acc:
        best_acc = test_acc
        best_labels = all_labels
        best_preds = all_preds

        torch.save(
            {
                "classifier_state_dict": classifier.state_dict(),
                "label2idx": label2idx,
                "idx2label": idx2label,
                "best_acc": best_acc,
            },
            CKPT_DIR / "clip_mlp_best.pth"
        )


print("\nBest test accuracy:", best_acc)


# =========================
# 9. 保存曲线图
# =========================

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_accs, label="train_acc")
plt.plot(range(1, EPOCHS + 1), test_accs, label="test_acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CLIP + MLP Accuracy Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "clip_mlp_acc_curve.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="train_loss")
plt.plot(range(1, EPOCHS + 1), test_losses, label="test_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CLIP + MLP Loss Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "clip_mlp_loss_curve.png")
plt.close()


# =========================
# 10. 保存混淆矩阵
# =========================

if best_labels is not None and best_preds is not None:
    cm = confusion_matrix(best_labels, best_preds)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[idx2label[i] for i in range(num_classes)]
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("CLIP + MLP Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "clip_mlp_confusion_matrix.png")
    plt.close()


print("训练完成。结果已保存到 outputs 文件夹。")
