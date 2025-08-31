#check class distributions
#box size distributions
#aspect ratio distributions
#Number of Boxes per Image
#Count images with multiple classes

# src/eda.py
from collections import Counter
import os
from glob import glob
import numpy as np

def check_class_distributions(label_dir):
    class_counts = Counter()
    label_files = glob(os.path.join(label_dir, "*.txt"))
    for path in label_files:
        with open(path) as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_counts[class_id] += 1
    return class_counts

def check_class_distributions_folder(roi_dir):
    from collections import Counter
    class_counts = Counter()
    for class_name in os.listdir(roi_dir):
        class_path = os.path.join(roi_dir, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) if f.endswith(".jpg")])
            class_counts[class_name] = count
    return class_counts


def box_size_distributions(label_dir):
    box_areas = []
    widths = []
    heights = []
    label_files = glob(os.path.join(label_dir, "*.txt"))
    for path in label_files:
        with open(path) as f:
            for line in f:
                if line.strip():
                    _, cx, cy, w, h = map(float, line.strip().split())
                    box_areas.append(w * h)
                    widths.append(w)
                    heights.append(h)
    return box_areas, widths, heights

def count_boxes_per_image(label_dir):
    box_counts = []
    label_files = glob(os.path.join(label_dir, "*.txt"))
    for path in label_files:
        with open(path) as f:
            lines = [line for line in f if line.strip()]
            box_counts.append(len(lines))
    return box_counts

def count_images_with_multiple_classes(label_dir):
    count = 0
    label_files = glob(os.path.join(label_dir, "*.txt"))
    for path in label_files:
        classes_in_img = set()
        with open(path) as f:
            for line in f:
                if line.strip():
                    cls_id = int(line.split()[0])
                    classes_in_img.add(cls_id)
        if len(classes_in_img) > 1:
            count += 1
    return count

