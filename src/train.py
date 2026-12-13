import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import BrainTumorDataset
from src.model import BrainTumorCNN


def run_epoch(model, loader, criterion, optimizer, device, is_train):
    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    base_dir = r"C:\projects\brain tumor detection"
    train_dir = os.path.join(base_dir, "dataset", "training")
    test_dir = os.path.join(base_dir, "dataset", "testing")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_dataset = BrainTumorDataset(train_dir, is_train=True)
    test_dataset = BrainTumorDataset(test_dir, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = BrainTumorCNN(num_classes=len(train_dataset.classes), dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    epochs = 25
    best_acc = 0.0
    best_model_path = os.path.join(models_dir, "best_cnn.pth")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, is_train=True
        )
        test_loss, test_acc = run_epoch(
            model, test_loader, criterion, optimizer, device, is_train=False
        )

        scheduler.step(test_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] (LR: {current_lr:.6f}) "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc * 100:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Saved new best model ({best_acc * 100:.2f}%) to {best_model_path}")

    print(f"\nTraining finished! Best Test Accuracy: {best_acc * 100:.2f}%")


if __name__ == "__main__":
    main()