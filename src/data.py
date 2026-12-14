from PIL import Image
import torch
from pathlib import Path


def load_sample(row, image_dir, transform):
    image_path = Path(image_dir) / row["image"]

    with Image.open(image_path) as photo:
        image_tensor = transform(photo.convert("RGB"))

    return image_tensor, int(row["label"])


def load_batch(rows, image_dir, transform):
    images = []
    labels = []

    for _, row in rows.iterrows():
        image, label = load_sample(row, image_dir, transform)
        images.append(image)
        labels.append(label)

    return torch.stack(images), torch.tensor(labels, dtype=torch.long)