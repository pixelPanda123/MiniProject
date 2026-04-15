import os
import shutil
import random

# ===== CONFIG =====
SOURCE_DIR = "dataset_raw"   # your current dataset
DEST_DIR = "dataset"         # new structured dataset

SPLIT_RATIO = (0.7, 0.15, 0.15)  # train, val, test

random.seed(42)

# ===== CREATE FOLDERS =====
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(DEST_DIR, split), exist_ok=True)

# ===== PROCESS EACH CLASS =====
for class_name in os.listdir(SOURCE_DIR):
    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    n = len(images)
    train_end = int(n * SPLIT_RATIO[0])
    val_end = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1]))

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, split_images in splits.items():
        split_class_dir = os.path.join(DEST_DIR, split, class_name)
        os.makedirs(split_class_dir, exist_ok=True)

        for img in split_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(split_class_dir, img)
            shutil.copy2(src, dst)

print("Dataset split complete.")

print("SOURCE:", SOURCE_DIR)
print("DEST:", DEST_DIR)