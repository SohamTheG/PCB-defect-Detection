from PIL import ImageDraw

def draw_yolo_boxes(image, label_lines, class_names=None):
    """
    Draws YOLO-format bounding boxes on the image.
    
    Args:
        image (PIL.Image): Image object
        label_lines (list): List of lines from label file
        class_names (list): Optional list of class names
    
    Returns:
        PIL.Image with boxes drawn
    """
    draw = ImageDraw.Draw(image)
    W, H = image.size

    for line in label_lines:
        if not line.strip():
            continue
        parts = line.strip().split()
        cls, x, y, w, h = map(float, parts)
        
        # Convert YOLO center format to box corners
        x1 = (x - w/2) * W
        y1 = (y - h/2) * H
        x2 = (x + w/2) * W
        y2 = (y + h/2) * H

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        if class_names:
            draw.text((x1, y1), class_names[int(cls)], fill="red")

    return image
