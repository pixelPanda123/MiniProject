from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_loaders(data_dir, batch_size=32):

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    print("Loading datasets...")

    train_data = datasets.ImageFolder(f"{data_dir}/train", transform=train_transform)
    val_data = datasets.ImageFolder(f"{data_dir}/val", transform=val_transform)

    print("Datasets loaded.")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size, num_workers=0)

    return train_loader, val_loader, train_data.classes


# Debug run
if __name__ == "__main__":
    get_loaders("dataset")