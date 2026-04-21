import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# --- Data Setup ---
transform = transforms.Compose([
    transforms.ToTensor()
])

train_data = datasets.FashionMNIST(root='data', train=True, download=True, transform=transform)
test_data = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

# --- Tiny-VGG Model ---
class TinyVGG(nn.Module):
    def __init__(self):
        super(TinyVGG, self).__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(1, 10, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(10, 10, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(10, 20, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(20, 20, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(20 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        return self.classifier(x)

# --- Training Function ---
def train(model, loader, loss_fn, optimizer, epochs=10):
    train_loss, train_acc = [], []
    for epoch in range(epochs):
        model.train()
        total_loss, correct = 0, 0
        for X, y in loader:
            y_pred = model(X)
            loss = loss_fn(y_pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (y_pred.argmax(1) == y).sum().item()

        acc = correct / len(loader.dataset)
        train_loss.append(total_loss / len(loader))
        train_acc.append(acc)
        print(f"Epoch {epoch+1}: Loss={train_loss[-1]:.4f}, Accuracy={train_acc[-1]*100:.2f}%")
    return train_loss, train_acc

# --- Evaluation Function ---
def evaluate(model, loader):
    model.eval()
    correct = 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for X, y in loader:
            outputs = model(X)
            predictions = outputs.argmax(1)
            correct += (predictions == y).sum().item()
            y_true.extend(y.numpy())
            y_pred.extend(predictions.numpy())
    accuracy = correct / len(loader.dataset)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot()
    plt.show()

# --- Run Training ---
model = TinyVGG()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

train_loss, train_acc = train(model, train_loader, loss_fn, optimizer, epochs=10)
evaluate(model, test_loader)

# --- Plotting Curves ---
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(train_loss, label="Loss")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_acc, label="Accuracy")
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --- Task 2: Visualize Feature Maps ---
def visualize_feature_maps(model, dataset):
    model.eval()
    with torch.no_grad():
        img, label = dataset[0]
        img = img.unsqueeze(0)  # Add batch dimension
        feature_maps = model.conv_block_1(img)  # Shape: [1, 10, 14, 14]
        print(f"Visualizing {feature_maps.shape[1]} feature maps of size {feature_maps.shape[2]}x{feature_maps.shape[3]}")
        fig, axs = plt.subplots(2, 5, figsize=(12, 5))
        for i in range(10):
            ax = axs[i//5, i%5]
            ax.imshow(feature_maps[0, i].numpy(), cmap="gray")
            ax.set_title(f"Map {i+1}")
            ax.axis('off')
        plt.tight_layout()
        plt.show()

visualize_feature_maps(model, test_data)
