
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.dataset import BrainTumorDataset
from torch.utils.data import DataLoader

train_path = r"C:\projects\brain tumor detection\dataset\training"

# Load training dataset
dataset = BrainTumorDataset(train_path)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

channel_sum = torch.zeros(3)
channel_squared_sum = torch.zeros(3)
total_pixels = 0

for images, labels in loader:

    # Calculate pixel statistics for each channel
    channel_sum += images.sum(dim=[0, 2, 3])
    channel_squared_sum += (images ** 2).sum(dim=[0, 2, 3])

    total_pixels += images.shape[0] * images.shape[2] * images.shape[3]

mean = channel_sum / total_pixels
std = torch.sqrt(channel_squared_sum / total_pixels - mean ** 2)

print("Training dataset pixel statistics")
print("Mean:", mean)
print("Standard deviation:", std)

print("\nPixel distribution test completed!")
