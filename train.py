import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from sklearn.utils.class_weight import compute_class_weight
from dataset_loader import get_loaders
from model import LiteAttnRAINet as LiteRaiNet
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ------------------ Configuration ------------------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

EPOCHS = 25
LR = 1e-3
UNFREEZE_EPOCH = 5
PATIENCE = 5

# ------------------ Reproducibility ------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

# ------------------ Training Function ------------------
def train():
    set_seed(42)

    print("Loading datasets...")
    train_loader, val_loader, classes = get_loaders("dataset")
    print("Datasets loaded.")

    model = LiteRaiNet(len(classes)).to(DEVICE)

    # Freeze backbone initially
    for param in model.features.parameters():
        param.requires_grad = False

    # ------------------ Class Weights ------------------
    targets = train_loader.dataset.targets
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(targets),
        y=targets
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)

    # ------------------ Loss & Optimizer ------------------
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.1
    )

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.3, patience=2
    )

    best_acc = 0
    epochs_no_improve = 0

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    # ------------------ Training Loop ------------------
    for epoch in range(EPOCHS):
        if epoch == UNFREEZE_EPOCH:
            print("🔓 Unfreezing backbone for fine-tuning...")
            for param in model.features.parameters():
                param.requires_grad = True

            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=LR / 10
            )

        # -------- Training --------
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        avg_loss = total_loss / len(train_loader)

        # -------- Validation --------
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        scheduler.step(val_acc)

        history["train_loss"].append(avg_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # -------- Early Stopping --------
        if val_acc > best_acc:
            best_acc = val_acc
            epochs_no_improve = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "history": history
            }, "best_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("⏹️ Early stopping triggered.")
                break

    print(f"✅ Best Validation Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    train()