import os
from glob import glob
from PIL import Image

def load_image_label_pairs(data_dir):
    """
    Loads image and label file paths from the given dataset split folder.
    Args:
        data_dir (str): Path to 'train', 'val', or 'test' folder

    Returns:
        List of (image_path, label_path) tuples
    """
    image_paths = sorted(glob(os.path.join(data_dir, "images", "*")))
    label_paths = sorted(glob(os.path.join(data_dir, "labels", "*")))

    assert len(image_paths) == len(label_paths), "Mismatch between images and labels"

    return list(zip(image_paths, label_paths))


def load_image(path):
    return Image.open(path).convert("RGB")

def load_label(path):
    # Customize based on label format
    with open(path, 'r') as f:
        return f.read().strip()
