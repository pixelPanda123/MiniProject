import os
import shutil
import random

SOURCE_DIR = "dataset_raw"
DEST_DIR = "dataset"

SPLIT_RATIO = (0.7, 0.15, 0.15)
VALID_EXT = (".jpg", ".jpeg", ".png")

random.seed(42)

def clean_ds_store(path):
    for root, dirs, files in os.walk(path):
        for file in files:
            if file == ".DS_Store":
                os.remove(os.path.join(root, file))

def split_dataset():
    print("Cleaning junk files...")
    clean_ds_store(SOURCE_DIR)

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(DEST_DIR, split), exist_ok=True)

    for class_name in os.listdir(SOURCE_DIR):
        class_path = os.path.join(SOURCE_DIR, class_name)

        if not os.path.isdir(class_path):
            continue

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(VALID_EXT)
        ]

        if len(images) == 0:
            print(f"Skipping {class_name}, no valid images")
            continue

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

        print(f"{class_name} done")

    print("✅ Dataset split complete")

if __name__ == "__main__":
    split_dataset()