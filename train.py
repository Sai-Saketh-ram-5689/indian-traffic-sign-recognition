"""
Train the 59-class Indian traffic sign classifier (EfficientNet-B0 + MLP head).

This is the training script that produced best_model.pth, with the dataset and
output locations turned into arguments. The model, splits, augmentation,
optimiser and schedule are unchanged.

Expected dataset layout:
    <data-dir>/traffic_sign.csv          columns ClassId, Name
    <data-dir>/Images/<class_id>/*.png   one folder per class, 0..58 (.jpg/.jpeg also read)

Usage:
    python train.py --data-dir path/to/Indian-Traffic-Sign-Dataset
"""

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the plot to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

NUM_CLASSES = 59


class TrafficSignDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.valid_indices = [i for i, p in enumerate(image_paths) if os.path.exists(p)]
        print(f"Dataset: {len(self.valid_indices)}/{len(image_paths)} valid images")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        try:
            image = Image.open(self.image_paths[actual_idx]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color="gray")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[actual_idx]


class SimpleEfficientNet(nn.Module):
    """Same architecture as streamlit_app.py: EfficientNet-B0 features -> 512 -> 59."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        with torch.no_grad():
            feature_dim = self.backbone(torch.randn(1, 3, 224, 224)).shape[1]
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_class_names(data_dir: Path) -> dict:
    df = pd.read_csv(data_dir / "traffic_sign.csv")
    return dict(zip(df["ClassId"], df["Name"]))


def scan_images(images_dir: Path):
    image_paths, labels = [], []
    for class_id in tqdm(range(NUM_CLASSES), desc="Scanning classes"):
        class_dir = images_dir / str(class_id)
        if class_dir.exists():
            for ext in ["*.png", "*.jpg", "*.jpeg"]:
                for img_path in class_dir.glob(ext):
                    image_paths.append(str(img_path))
                    labels.append(class_id)
    print(f"Found {len(image_paths)} images across {len(set(labels))} classes")
    return image_paths, labels


def create_data_splits(image_paths, labels):
    """Stratified 70 / 15 / 15 split with a fixed seed."""
    X, y = np.array(image_paths), np.array(labels)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp  # 0.176 ~ 0.15 / 0.85
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_transforms(mode="train"):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if mode == "train":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomHorizontalFlip(0.1),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])


def create_data_loaders(splits, batch_size, num_workers):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
    train_ds = TrafficSignDataset(X_train.tolist(), y_train.tolist(), get_transforms("train"))
    val_ds = TrafficSignDataset(X_val.tolist(), y_val.tolist(), get_transforms("val"))
    test_ds = TrafficSignDataset(X_test.tolist(), y_test.tolist(), get_transforms("test"))
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )


class TrafficSignTrainer:
    def __init__(self, model, train_loader, val_loader, device, output_dir: Path, learning_rate=0.001):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.output_dir = output_dir
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="max", factor=0.5, patience=3)
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        self.best_val_acc = 0.0

    def _run_epoch(self, loader, train: bool):
        self.model.train(train)
        running_loss, correct, total = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            pbar = tqdm(loader, desc="Training" if train else "Validation")
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                running_loss += loss.item()
                correct += output.argmax(dim=1).eq(target).sum().item()
                total += target.size(0)
                pbar.set_postfix(loss=f"{running_loss / len(loader):.4f}", acc=f"{100.0 * correct / total:.2f}%")
        return running_loss / len(loader), 100.0 * correct / total

    def save_checkpoint(self, epoch, val_acc):
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_acc": val_acc,
            }, self.output_dir / "best_model.pth")
            print(f"New best model saved. Val acc: {val_acc:.2f}%")

    def train(self, num_epochs):
        start = time.time()
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            train_loss, train_acc = self._run_epoch(self.train_loader, train=True)
            val_loss, val_acc = self._run_epoch(self.val_loader, train=False)
            self.scheduler.step(val_acc)
            for key, value in zip(self.history, (train_loss, train_acc, val_loss, val_acc)):
                self.history[key].append(value)
            self.save_checkpoint(epoch + 1, val_acc)
            print(f"Train loss {train_loss:.4f} | acc {train_acc:.2f}%")
            print(f"Val   loss {val_loss:.4f} | acc {val_acc:.2f}%")
            print(f"LR {self.optimizer.param_groups[0]['lr']:.2e}")

        print(f"\nTraining finished in {(time.time() - start) / 60:.1f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        with open(self.output_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)
        self.plot_history()

    def plot_history(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(self.history["train_loss"], label="Train loss")
        ax1.plot(self.history["val_loss"], label="Val loss")
        ax1.set_xlabel("Epoch"), ax1.set_ylabel("Loss"), ax1.legend(), ax1.grid(True)
        ax2.plot(self.history["train_acc"], label="Train acc")
        ax2.plot(self.history["val_acc"], label="Val acc")
        ax2.set_xlabel("Epoch"), ax2.set_ylabel("Accuracy (%)"), ax2.legend(), ax2.grid(True)
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_history.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder with traffic_sign.csv and Images/")
    parser.add_argument("--output-dir", type=Path, default=Path("training_results"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    if not (args.data_dir / "traffic_sign.csv").exists() or not (args.data_dir / "Images").is_dir():
        parser.error(f"{args.data_dir} must contain traffic_sign.csv and an Images/ folder")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    class_names = load_class_names(args.data_dir)
    print(f"{len(class_names)} class names loaded")
    image_paths, labels = scan_images(args.data_dir / "Images")
    splits = create_data_splits(image_paths, labels)
    train_loader, val_loader, _ = create_data_loaders(splits, args.batch_size, args.num_workers)

    model = SimpleEfficientNet(NUM_CLASSES)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    TrafficSignTrainer(model, train_loader, val_loader, device, args.output_dir, args.lr).train(args.epochs)
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
