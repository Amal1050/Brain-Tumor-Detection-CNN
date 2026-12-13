import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


MEAN = [0.1840, 0.1840, 0.1840]
STD = [0.1978, 0.1979, 0.1979]


class BrainTumorDataset(Dataset):

    def __init__(self, root_dir, is_train=False):

        self.root_dir = root_dir
        self.is_train = is_train

        self.classes = [
            "glioma",
            "meningioma",
            "notumor",
            "pituitary"
        ]

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(self.classes)
        }

        self.image_paths = []
        self.labels = []

        transform_steps = [
            transforms.Resize((224, 224)),
            transforms.Lambda(lambda image: image.convert("RGB")),
        ]

        if self.is_train:
            transform_steps.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
            ])

        transform_steps.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])

        self.transform = transforms.Compose(transform_steps)

        for class_name in self.classes:

            class_folder = os.path.join(root_dir, class_name)

            for image_name in os.listdir(class_folder):

                image_path = os.path.join(class_folder, image_name)

                self.image_paths.append(image_path)
                self.labels.append(self.class_to_idx[class_name])

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        image = Image.open(image_path)

        image = self.transform(image)

        return image, label