
import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import BrainTumorDataset

# Dataset paths
train_path = r"C:\projects\brain tumor detection\dataset\training"
test_path = r"C:\projects\brain tumor detection\dataset\testing"

# Load datasets
train_dataset = BrainTumorDataset(train_path)
test_dataset = BrainTumorDataset(test_path)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

# Load one sample image
image, label = train_dataset[0]

print("\nSample image details")
print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Pixel value range:", image.min().item(), "to", image.max().item())
print("Class label:", label)

# Verify dimensions
assert image.shape == (3, 224, 224)
assert image.dtype == torch.float32

print("\nDataset test PASSED!")
