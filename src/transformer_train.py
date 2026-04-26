from pathlib import Path
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torchvision import transforms

from dataset import build_dataloaders


# =========================
# 1. 基础配置（调参后）
# =========================

SEED = 42

IMAGE_SIZE = 64
PATCH_SIZE = 8
EMBED_DIM = 192
NUM_HEADS = 6
NUM_LAYERS = 4
MLP_DIM = 512
DROPOUT = 0.15

BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 5#这次不练10轮了，笔记本有点烫
PATIENCE = 6

LR = 3e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset2"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
CKPT_DIR = OUTPUT_DIR / "checkpoints"

FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)


# =========================
# 2. 图像预处理
# =========================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# =========================
# 3. Patch Embedding
# =========================

class PatchEmbedding(nn.Module):
    def __init__(self, image_size=64, patch_size=8, in_channels=3, embed_dim=192):
        super().__init__()
        assert image_size % patch_size == 0, "image_size 必须能被 patch_size 整除"

        self.num_patches_per_side = image_size // patch_size
        self.num_patches = self.num_patches_per_side ** 2

        # Conv patchify 比手工 flatten + Linear 更稳、速度也更好
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)          # [B, D, H/P, W/P]
        x = x.flatten(2)          # [B, D, N]
        x = x.transpose(1, 2)     # [B, N, D]
        return x


# =========================
# 4. Transformer 分类器
# =========================

class TransformerClassifier(nn.Module):
    def __init__(
        self,
        image_size=64,
        patch_size=8,
        embed_dim=192,
        num_heads=6,
        num_layers=4,
        mlp_dim=512,
        num_classes=5,
        dropout=0.15,
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=3,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.patch_embed(x)   # [B, N, D]
        bsz = x.size(0)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)  # [B, 1, D]
        x = torch.cat((cls_tokens, x), dim=1)            # [B, N+1, D]
        x = x + self.pos_embed
        x = self.pos_drop(x)
        x = self.encoder(x)
        x = self.norm(x[:, 0])    # CLS token
        logits = self.classifier(x)
        return logits


# =========================
# 5. 加载数据
# =========================

train_loader, test_loader, label2idx, idx2label = build_dataloaders(
    dataset_dir=str(DATASET_DIR),
    train_transform=train_transform,
    test_transform=test_transform,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

num_classes = len(label2idx)
print("num_classes =", num_classes)
print("label2idx =", label2idx)


# =========================
# 6. 初始化模型、损失、优化器
# =========================

model = TransformerClassifier(
    image_size=IMAGE_SIZE,
    patch_size=PATCH_SIZE,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    mlp_dim=MLP_DIM,
    num_classes=num_classes,
    dropout=DROPOUT,
).to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)


# =========================
# 7. 训练与评估函数
# =========================

def train_one_epoch():
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    print(f"开始训练一个 epoch，总 batch 数: {len(train_loader)}")

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        if batch_idx % 20 == 0:
            print(
                f"batch [{batch_idx}/{len(train_loader)}] | "
                f"current_loss={loss.item():.4f}"
            )

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc


@torch.no_grad()
def evaluate():
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_preds = []
    all_labels = []

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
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
best_epoch = 0
epochs_no_improve = 0

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch()
    test_loss, test_acc, all_labels, all_preds = evaluate()
    scheduler.step()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)

    lr_now = optimizer.param_groups[0]["lr"]
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] | lr={lr_now:.6f} | "
        f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
        f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f}"
    )

    if test_acc > best_acc:
        best_acc = test_acc
        best_labels = all_labels
        best_preds = all_preds
        best_epoch = epoch + 1
        epochs_no_improve = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "label2idx": label2idx,
                "idx2label": idx2label,
                "best_acc": best_acc,
                "best_epoch": best_epoch,
                "config": {
                    "image_size": IMAGE_SIZE,
                    "patch_size": PATCH_SIZE,
                    "embed_dim": EMBED_DIM,
                    "num_heads": NUM_HEADS,
                    "num_layers": NUM_LAYERS,
                    "mlp_dim": MLP_DIM,
                    "batch_size": BATCH_SIZE,
                    "epochs": EPOCHS,
                    "lr": LR,
                    "weight_decay": WEIGHT_DECAY,
                    "label_smoothing": LABEL_SMOOTHING,
                },
            },
            CKPT_DIR / "transformer_best.pth",
        )
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= PATIENCE:
        print(f"Early stopping at epoch {epoch + 1} (patience={PATIENCE})")
        break

print(f"\nBest test accuracy: {best_acc:.4f} (epoch {best_epoch})")


# =========================
# 9. 保存曲线图
# =========================

epoch_range = range(1, len(train_accs) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epoch_range, train_accs, label="train_acc")
plt.plot(epoch_range, test_accs, label="test_acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Transformer Accuracy Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "transformer_acc_curve.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(epoch_range, train_losses, label="train_loss")
plt.plot(epoch_range, test_losses, label="test_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Transformer Loss Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "transformer_loss_curve.png")
plt.close()


# =========================
# 10. 保存混淆矩阵
# =========================

if best_labels is not None and best_preds is not None:
    cm = confusion_matrix(best_labels, best_preds)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[idx2label[i] for i in range(num_classes)],
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Transformer Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "transformer_confusion_matrix.png")
    plt.close()

print("Transformer 训练完成，结果已保存到 outputs 文件夹。")
