import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import TBCNN

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = r'C:\Users\COMPUMARTS\Desktop\Task 1\TB_Chest_Radiography_Database'
    
    train_loader, val_loader = get_dataloaders(data_path)
    model = TBCNN().to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).float().unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1} - Loss: {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "TBCNN_model.pth")
    print("Training Complete & Model Saved!")

if __name__ == "__main__":
    train_model()