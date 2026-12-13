import argparse
import os
import torch
from PIL import Image
from torchvision import transforms

from src.dataset import MEAN, STD
from src.model import BrainTumorCNN


CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def predict_image(image_path: str, model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BrainTumorCNN(num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    image = Image.open(image_path)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(probs.argmax().item())
    pred_class = CLASSES[pred_idx]
    confidence = float(probs[pred_idx].item()) * 100.0

    print(f"Image: {image_path}")
    print(f"Predicted Class: {pred_class} ({confidence:.2f}%)")
    print("All class probabilities:")
    for cls_name, p in zip(CLASSES, probs.tolist()):
        print(f"  - {cls_name:10s}: {p * 100.0:6.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Predict brain tumor class from an MRI image.")
    parser.add_argument("image_path", help="Path to a single MRI image file")
    parser.add_argument(
        "--model",
        default=r"C:\projects\brain tumor detection\models\best_cnn.pth",
        help="Path to trained model weights",
    )
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    predict_image(args.image_path, args.model)


if __name__ == "__main__":
    main()