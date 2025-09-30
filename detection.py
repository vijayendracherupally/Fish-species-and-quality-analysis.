from ultralytics import YOLO
import numpy as np
from typing import List, Tuple

# Load YOLOv8 model for detection (assume pre-trained on fish or COCO; fine-tune as needed)
yolo_model = YOLO('yolov8n.pt')  # Use 'yolov8n.pt' for nano model; replace with custom trained if available

def detect_fish(image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
    """Detect fish in the image using YOLOv8."""
    results = yolo_model(image)
    detections = results[0].boxes.data.cpu().numpy()  # [x1, y1, x2, y2, conf, class]
    fish_detections = [(int(det[0]), int(det[1]), int(det[2]), int(det[3]), det[4])
                       for det in detections if det[5] == 0]  # Assume class 0 is 'fish'; adjust
    return fish_detections