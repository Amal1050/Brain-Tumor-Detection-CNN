
import matplotlib.pyplot as plt
from PIL import Image
import os

dataset_path = r"C:\projects\brain tumor detection\dataset\training"

classes = ["glioma", "meningioma", "notumor", "pituitary"]

plt.figure(figsize=(12, 8))

for i, class_name in enumerate(classes):

    folder = os.path.join(dataset_path, class_name)

    image_name = os.listdir(folder)[0]

    image_path = os.path.join(folder, image_name)

    image = Image.open(image_path)

    plt.subplot(2, 2, i + 1)
    plt.imshow(image, cmap="gray")
    plt.title(class_name)
    plt.axis("off")

plt.tight_layout()
plt.show()
