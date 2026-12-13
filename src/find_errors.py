import os
import matplotlib.pyplot as plt
import torch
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

    errors = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images_gpu = images.to(device)
            logits = model(images_gpu)
            probs = torch.softmax(logits, dim=1).cpu()
            preds = probs.argmax(dim=1)

            for i in range(images.size(0)):
                true_idx = int(labels[i].item())
                pred_idx = int(preds[i].item())
                if true_idx != pred_idx:
                    dataset_idx = batch_idx * test_loader.batch_size + i
                    img_path = test_dataset.image_paths[dataset_idx]
                    conf = float(probs[i, pred_idx].item()) * 100.0
                    errors.append((
                        os.path.basename(img_path),
                        test_dataset.classes[true_idx],
                        test_dataset.classes[pred_idx],
                        conf,
                    ))

    print(f"Total misclassified images: {len(errors)} / {len(test_dataset)}")
    print("\nFirst 12 misclassified images:")
    for fname, actual, pred, conf in errors[:12]:
        print(f"  - {fname:22s} | Actual: {actual:10s} | Pred: {pred:10s} ({conf:.2f}%)")

    summary_path = os.path.join(results_dir, "misclassified_list.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for fname, actual, pred, conf in errors:
            f.write(f"{fname}\tActual:{actual}\tPred:{pred}\tConf:{conf:.2f}%\n")

    print(f"\nSaved full error list to {summary_path}")


if __name__ == "__main__":
    main()