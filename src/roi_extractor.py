import os
from glob import glob
from PIL import Image
from collections import defaultdict

class ROIExtractor:
    def __init__(self, image_dir, label_dir, output_dir, size=(64, 64), margin=0.1):
        # store the dirs
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.output_dir = output_dir
        self.size = size
        self.margin = margin
    
    def class_id_to_name(self, class_id):
        class_names = [
            "mouse_bite", "spur", "missing_hole",
            "short", "open_circuit", "spurious_copper"
        ]
        return class_names[class_id]

    
    def extract_all(self):
        label_paths = glob(os.path.join(self.label_dir, "*.txt"))
        class_counters = defaultdict(int)
    
        for label_path in label_paths:
            # Get corresponding image path
            basename = os.path.basename(label_path).replace(".txt", ".jpg")
            image_path = os.path.join(self.image_dir, basename)
    
            # Skip if image not found
            if not os.path.exists(image_path):
                print("image_not_found:" + image_path)
                continue
    
            img = Image.open(image_path).convert("RGB")
    
            # Read label file
            with open(label_path, "r") as f:
                for line in f:
                    if line.strip():
                        parts = line.strip().split()
                        class_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:])
    
                        roi = self.extract_single_bbox(img, class_id, cx, cy, w, h)
    
                        # Define class folder name
                        class_name = self.class_id_to_name(class_id)
                        class_dir = os.path.join(self.output_dir, class_name)
                        os.makedirs(class_dir, exist_ok=True)
    
                        # Save ROI image with incrementing name
                        class_counters[class_name] += 1
                        filename = f"{class_counters[class_name]:05}.jpg"
                        roi.save(os.path.join(class_dir, filename))

    def extract_single_bbox(self, img, class_id, cx, cy, w, h):
        W, H = img.size
        margin = self.margin
    
        # Add margin
        w *= (1 + margin)
        h *= (1 + margin)
    
        # Convert to pixel coordinates
        x1 = int((cx - w / 2) * W)
        x2 = int((cx + w / 2) * W)
        y1 = int((cy - h / 2) * H)
        y2 = int((cy + h / 2) * H)
    
        # Clamp to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)
    
        # Crop + resize
        roi = img.crop((x1, y1, x2, y2))
        roi = roi.resize(self.size)
    
        return roi
        