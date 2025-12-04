import os

class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    PROCESSED_FOLDER = os.path.join(BASE_DIR, "processed")
    LOG_FOLDER = os.path.join(BASE_DIR, "logs")
    ALERT_SNAPSHOT_FOLDER = os.path.join(LOG_FOLDER, "snapshots")

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)
    os.makedirs(ALERT_SNAPSHOT_FOLDER, exist_ok=True)

    YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
    REXNET_MODEL_PATH = os.path.join(BASE_DIR, "models", "exam_cheating_best_model.pth")

    RISK_THRESHOLD_LOW = 0.3
    RISK_THRESHOLD_MED = 0.6
    RISK_THRESHOLD_HIGH = 0.8
