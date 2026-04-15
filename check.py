import os

root = "dataset_new/train"

for class_name in os.listdir(root):
    class_path = os.path.join(root, class_name)
    if os.path.isdir(class_path):
        files = os.listdir(class_path)
        print(class_name, "->", len(files), "files")