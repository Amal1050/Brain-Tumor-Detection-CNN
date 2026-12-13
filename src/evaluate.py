import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.dataset import BrainTumorDataset
from src.model import BrainTumorCNN


def main():
    base_dir = r"C:\projects\brain tumor detection"
    test_dir = os.path.join(base_dir, "dataset", "testing")
    model_path = os.path.join(base_dir, "models", "best_cnn.pth")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataset = BrainTumorDataset(test_dir, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = BrainTumorCNN(num_classes=len(test_dataset.classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    report = classification_report(
        all_labels,
        all_preds,
        target_names=test_dataset.classes,
        digits=4,
    )
    print(report)

    report_path = os.path.join(results_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=test_dataset.classes,
        yticklabels=test_dataset.classes,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Brain Tumor CNN Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    print(f"Saved report to {report_path}")
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()