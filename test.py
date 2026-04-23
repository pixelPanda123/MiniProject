import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, top_k_accuracy_score
from dataset_loader import get_loaders

# ------------------------------------------------------------------
# Device Configuration (supports CPU, CUDA, and Apple Silicon MPS)
# ------------------------------------------------------------------
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ------------------------------------------------------------------
# Robust Model Import (handles naming inconsistencies)
# ------------------------------------------------------------------
try:
    from model import LiteRaiNet
except ImportError:
    from model import LiteAttnRAINet as LiteRaiNet

# ------------------------------------------------------------------
# Load Model Checkpoint Safely
# ------------------------------------------------------------------
def load_model(checkpoint_path, num_classes):
    model = LiteRaiNet(
        num_classes=num_classes,
        backbone_weights=None
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True  # Secure loading
    )

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        classes = checkpoint.get("classes", None)
    else:
        model.load_state_dict(checkpoint)
        classes = None

    model.eval()
    return model, classes

# ------------------------------------------------------------------
# Evaluation Function
# ------------------------------------------------------------------
def evaluate(model, test_loader, classes):
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # ------------------------------------------------------------------
    # Accuracy Metrics
    # ------------------------------------------------------------------
    accuracy = accuracy_score(all_labels, all_preds)
    top3_acc = top_k_accuracy_score(all_labels, all_probs, k=3)

    print(f"\n✅ Test Accuracy: {accuracy:.4f}")
    print(f"✅ Top-3 Accuracy: {top3_acc:.4f}\n")

    # ------------------------------------------------------------------
    # Classification Report
    # ------------------------------------------------------------------
    print("📊 Classification Report:")
    report = classification_report(
        all_labels,
        all_preds,
        target_names=classes,
        digits=4
    )
    print(report)

    # ------------------------------------------------------------------
    # Per-Class Accuracy
    # ------------------------------------------------------------------
    print("📌 Per-Class Accuracy:")
    cm = confusion_matrix(all_labels, all_preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    for idx, acc in enumerate(per_class_acc):
        print(f"{classes[idx]:40s}: {acc:.4f}")

    # ------------------------------------------------------------------
    # Confusion Matrix Visualization
    # ------------------------------------------------------------------
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.show()

    # ------------------------------------------------------------------
    # Save Predictions to CSV
    # ------------------------------------------------------------------
    df = pd.DataFrame({
        "True Label": [classes[i] for i in all_labels],
        "Predicted Label": [classes[i] for i in all_preds]
    })
    df.to_csv("predictions.csv", index=False)
    print("\n📁 Predictions saved to 'predictions.csv'")

# ------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------
def main():
    print("Loading datasets...")
    # Ensure dataset_loader supports include_test=True
    train_loader, val_loader, classes, test_loader = get_loaders(
        "dataset",
        include_test=True
    )
    print("Datasets loaded.")

    # Load model
    model, checkpoint_classes = load_model(
        "best_model.pth",
        num_classes=len(classes)
    )

    # Prefer classes stored in checkpoint if available
    if checkpoint_classes is not None:
        classes = checkpoint_classes

    evaluate(model, test_loader, classes)

if __name__ == "__main__":
    main()
