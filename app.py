import os
import cv2
import numpy as np
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
)

from config import Config
from video_processor import VideoProcessor
from detectors.object_detector import ObjectDetector
from detectors.headpose_detector import HeadPoseDetector
from detectors.person_tracker import PersonTracker
from detectors.behavior_analyzer import BehaviorAnalyzer
from alerts.alert_manager import AlertManager

PHONE_LABELS = {"cell phone", "phone", "mobile"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER

obj_detector = ObjectDetector()
head_detector = HeadPoseDetector()
person_tracker = PersonTracker()
behavior_analyzer = BehaviorAnalyzer()
alert_manager = AlertManager()

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/upload")
def upload_page():
    return render_template("upload.html")

@app.route("/live")
def live_page():
    return render_template("live.html")

@app.route("/history")
def history_page():
    events = alert_manager.load_history()
    return render_template("history.html", events=events)

@app.route("/processed/<path:filename>")
def serve_processed(filename):
    return send_from_directory(Config.PROCESSED_FOLDER, filename)

@app.route("/alert_image/<path:filename>")
def alert_image(filename):
    return send_from_directory(Config.ALERT_SNAPSHOT_FOLDER, filename)

@app.route("/upload_video", methods=["POST"])
def upload_video():
    file = request.files.get("video")
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "No video file provided."}), 400

    save_path = os.path.join(Config.UPLOAD_FOLDER, file.filename)
    file.save(save_path)

    try:
        vp = VideoProcessor(save_path)
        result = vp.process_video()
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    rel_output = os.path.basename(result["output_video"])

    return jsonify({
        "success": True,
        "processed_video": rel_output,
        "incidents": result["incidents"],
        "filename": file.filename
    })

@app.route("/predict_live", methods=["POST"])
def predict_live():
    blob = request.files.get("frame")
    if not blob:
        return jsonify({"error": "no frame"}), 400

    npimg = np.frombuffer(blob.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]

    dets = obj_detector.detect(frame)
    tracks = person_tracker.update(frame, dets)
    phones = [d for d in dets if d["label"] in PHONE_LABELS]

    results = []

    for t in tracks:
        x1, y1, x2, y2 = t["bbox"]
        sid = t["id"]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        face = frame[y1:y2, x1:x2].copy()
        pose = head_detector.detect_pose(face)
        behavior, conf = behavior_analyzer.classify_behavior(face)

        phone_near = any(
            ph["bbox"][0] < x2 and ph["bbox"][2] > x1 and
            ph["bbox"][1] < y2 and ph["bbox"][3] > y1
            for ph in phones
        )

        risk = behavior_analyzer.risk_score(behavior, pose, phone_near)

        if risk >= Config.RISK_THRESHOLD_MED:
            alert_manager.log_event(frame, sid, behavior, risk)

        results.append({
            "id": sid,
            "bbox": [x1, y1, x2, y2],
            "pose": pose,
            "behavior": behavior,
            "risk": risk
        })

    for ph in phones:
        x1, y1, x2, y2 = ph["bbox"]
        results.append({
            "id": -1,
            "bbox": [x1, y1, x2, y2],
            "pose": "",
            "behavior": "phone",
            "risk": 0.8
        })

    return jsonify({"results": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
