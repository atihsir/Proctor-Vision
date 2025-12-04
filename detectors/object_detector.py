from ultralytics import YOLO
import numpy as np
from config import Config

class ObjectDetector:
    def __init__(self):
        self.model = YOLO(Config.YOLO_MODEL_PATH)

    def detect(self, frame):
        results = self.model(frame, imgsz=640, conf=0.4)[0]
        dets = []

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = results.names[cls]

            dets.append({
                "label": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2]
            })

        return dets
