
import os
from PIL import Image

dataset_path = r"C:\projects\brain tumor detection\dataset"

classes = ["glioma", "meningioma", "notumor", "pituitary"]

for split in ["training", "testing"]:

    print("\n", split.upper())

    for class_name in classes:

        folder = os.path.join(dataset_path, split, class_name)

        images = os.listdir(folder)

        print(f"\n{class_name}: {len(images)} images")

        image_path = os.path.join(folder, images[0])

        image = Image.open(image_path)

        print("Image size:", image.size)
        print("Image mode:", image.mode)
        print("Image format:", image.format)
