from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from preprocessing import get_transforms

def get_dataloaders(data_dir, batch_size=32):
    data_transform = get_transforms()

    full_data = datasets.ImageFolder(data_dir, transform=data_transform)
    
    train_size = int(0.8 * len(full_data))
    val_size = len(full_data) - train_size
    train_dataset, val_dataset = random_split(full_data, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader