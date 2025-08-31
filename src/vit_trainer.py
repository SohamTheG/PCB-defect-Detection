import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from vit_pytorch import ViT
import os


class ViTTrainer:
    def __init__(self, data_root, num_classes, batch_size=32, lr=3e-4, device=None):
        self.data_root = data_root
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 🔹 Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # 🔹 Dataset setup
        self._prepare_datasets()

        # 🔹 Model setup
        self.model = ViT(
            image_size=64,
            patch_size=8,
            num_classes=num_classes,
            dim=256,
            depth=6,
            heads=8,
            mlp_dim=512,
            dropout=0.1,
            emb_dropout=0.1
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def _prepare_datasets(self):
        """Loads datasets. If train/val folders exist, use them. Else, split automatically."""
        train_dir = os.path.join(self.data_root, "train")
        val_dir = os.path.join(self.data_root, "val")

        if os.path.exists(train_dir) and os.path.exists(val_dir):
            print("📂 Found train/val folders. Using them directly.")
            self.train_dataset = datasets.ImageFolder(train_dir, transform=self.transform)
            self.val_dataset = datasets.ImageFolder(val_dir, transform=self.transform)
        else:
            print("⚡ No train/val split found. Auto-splitting 80/20...")
            full_dataset = datasets.ImageFolder(self.data_root, transform=self.transform)
            train_size = int(0.8 * len(full_dataset))
            val_size = len(full_dataset) - train_size
            self.train_dataset, self.val_dataset = random_split(full_dataset, [train_size, val_size])

        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2)
        self.val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2)

    def train(self, epochs=10):
        for epoch in range(epochs):
            self.model.train()
            total_loss, correct, total = 0, 0, 0

            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

            train_acc = 100 * correct / total
            val_acc = self.evaluate()
            print(f"[Epoch {epoch+1}/{epochs}] Loss: {total_loss/len(self.train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    def evaluate(self):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        return 100 * correct / total
