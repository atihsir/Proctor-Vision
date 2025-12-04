import os
import json
from datetime import datetime
import cv2
from config import Config

class AlertManager:
    def __init__(self):
        self.snapshot_dir = Config.ALERT_SNAPSHOT_FOLDER
        self.log_file = os.path.join(Config.LOG_FOLDER, "alerts.jsonl")

    def log_event(self, frame, student_id, behavior, risk_score):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        img_name = f"alert_{ts}_id{student_id}.jpg"
        img_path = os.path.join(self.snapshot_dir, img_name)

        cv2.imwrite(img_path, frame)

        record = {
            "timestamp": ts,
            "student_id": int(student_id),
            "behavior": behavior,
            "risk_score": float(risk_score),
            "image": img_name,
        }

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def load_history(self):
        if not os.path.exists(self.log_file):
            return []
        events = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                events.append(json.loads(line))
        return events
