import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model import BrainTumorCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BrainTumorCNN(num_classes=4).to(device)

dummy_batch = torch.randn(8, 3, 224, 224, device=device)
output = model(dummy_batch)

print("Device:", device)
print("Output shape:", output.shape)
print("Model test PASSED!")