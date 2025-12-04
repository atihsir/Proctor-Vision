# import os
# from typing import Optional, Callable, Dict, List
# import cv2

# from detectors.object_detector import ObjectDetector
# from detectors.headpose_detector import HeadPoseDetector
# from detectors.person_tracker import PersonTracker
# from detectors.behavior_analyzer import BehaviorAnalyzer
# from alerts.alert_manager import AlertManager
# from config import Config

# PHONE_LABELS = {"cell phone", "phone", "mobile"}

# class VideoProcessor:
#     def __init__(self, video_path: str, output_dir: Optional[str] = None):
#         self.video_path = video_path
#         self.output_dir = output_dir or Config.PROCESSED_FOLDER
#         os.makedirs(self.output_dir, exist_ok=True)

#         self.obj = ObjectDetector()
#         self.pose = HeadPoseDetector()
#         self.track = PersonTracker()
#         self.beh = BehaviorAnalyzer()
#         self.alert = AlertManager()

#     def process_video(self, progress_callback: Optional[Callable] = None) -> Dict:
#         cap = cv2.VideoCapture(self.video_path)
#         if not cap.isOpened():
#             raise ValueError("Cannot open video")

#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         fps = cap.get(cv2.CAP_PROP_FPS)
#         w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

#         name = os.path.splitext(os.path.basename(self.video_path))[0]
#         out_path = os.path.join(self.output_dir, name + "_annotated.mp4")

#         writer = cv2.VideoWriter(
#             out_path,
#             cv2.VideoWriter_fourcc(*"mp4v"),
#             fps,
#             (w, h)
#         )

#         frame_idx = 0
#         incidents: List[Dict] = []

#         while True:
#             ok, frame = cap.read()
#             if not ok:
#                 break

#             dets = self.obj.detect(frame)
#             tracks = self.track.update(frame, dets)
#             phones = [d for d in dets if d["label"] in PHONE_LABELS]

#             for t in tracks:
#                 x1, y1, x2, y2 = t["bbox"]
#                 sid = t["id"]

#                 x1 = max(0, x1)
#                 y1 = max(0, y1)
#                 x2 = min(w - 1, x2)
#                 y2 = min(h - 1, y2)
#                 if x2 <= x1 or y2 <= y1:
#                     continue

#                 face = frame[y1:y2, x1:x2].copy()
#                 pose = self.pose.detect_pose(face)
#                 behavior, conf = self.beh.classify_behavior(face)

#                 phone_near = any(
#                     ph["bbox"][0] < x2 and ph["bbox"][2] > x1 and
#                     ph["bbox"][1] < y2 and ph["bbox"][3] > y1
#                     for ph in phones
#                 )

#                 risk = self.beh.risk_score(behavior, pose, phone_near)

#                 color = (0, 255, 0)
#                 if risk >= Config.RISK_THRESHOLD_HIGH:
#                     color = (0, 0, 255)
#                 elif risk >= Config.RISK_THRESHOLD_MED:
#                     color = (0, 165, 255)

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
#                 label = f"ID {sid} | {behavior} | {pose} | {risk:.2f}"
#                 cv2.putText(frame, label, (x1, max(20, y1 - 10)),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

#                 if risk >= Config.RISK_THRESHOLD_MED:
#                     self.alert.log_event(frame, sid, behavior, risk)
#                     incidents.append({
#                         "frame": frame_idx,
#                         "student_id": sid,
#                         "behavior": behavior,
#                         "pose": pose,
#                         "risk": risk
#                     })

#             writer.write(frame)

#             frame_idx += 1
#             if progress_callback:
#                 progress_callback(frame_idx, total_frames)

#         cap.release()
#         writer.release()

#         return {
#             "output_video": out_path,
#             "total_frames": total_frames,
#             "incidents": incidents
#         }

# video_processor.py
import os
from typing import Optional, Callable, Dict, List
import cv2

from detectors.object_detector import ObjectDetector
from detectors.headpose_detector import HeadPoseDetector
from detectors.person_tracker import PersonTracker
from detectors.behavior_analyzer import BehaviorAnalyzer
from alerts.alert_manager import AlertManager
from config import Config

PHONE_LABELS = {"cell phone", "mobile", "phone"}

class VideoProcessor:
    def __init__(self, video_path: str, output_dir: Optional[str] = None):
        self.video_path = video_path
        self.output_dir = output_dir or Config.PROCESSED_FOLDER
        os.makedirs(self.output_dir, exist_ok=True)

        # Load detectors
        self.obj = ObjectDetector()
        self.pose = HeadPoseDetector()
        self.track = PersonTracker()
        self.beh = BehaviorAnalyzer()
        self.alert = AlertManager()

    def process_video(self, progress_callback: Optional[Callable] = None) -> Dict:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError("Cannot open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        name = os.path.splitext(os.path.basename(self.video_path))[0]
        out_path = os.path.join(self.output_dir, name + "_annotated.mp4")

        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h)
        )

        frame_idx = 0
        incidents: List[Dict] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # -----------------------------
            # 1. YOLO object detection
            # -----------------------------
            detections = self.obj.detect(frame)

            # -----------------------------
            # 2. Track persons smoothly
            # -----------------------------
            tracks = self.track.update(frame, detections)

            # -----------------------------
            # 3. Identify phone detections
            # -----------------------------
            phone_objs = [
                d for d in detections if d["label"] in PHONE_LABELS
            ]

            # -----------------------------
            # 4. Process each tracked student
            # -----------------------------
            for T in tracks:
                sid = T["id"]
                x1, y1, x2, y2 = T["bbox"]

                # Bound check
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w - 1, x2)
                y2 = min(h - 1, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                face_crop = frame[y1:y2, x1:x2].copy()

                # Head pose estimation
                pose = self.pose.detect_pose(face_crop)

                # Behavior (via RexNet)
                behavior, conf = self.beh.classify_behavior(face_crop)

                # Check phone near person
                phone_near = any(
                    ph["bbox"][0] < x2 and ph["bbox"][2] > x1 and
                    ph["bbox"][1] < y2 and ph["bbox"][3] > y1
                    for ph in phone_objs
                )

                # Risk scoring
                risk = self.beh.risk_score(behavior, pose, phone_near)

                # Color coding
                if risk >= Config.RISK_THRESHOLD_HIGH:
                    color = (0, 0, 255)
                elif risk >= Config.RISK_THRESHOLD_MED:
                    color = (0, 165, 255)
                else:
                    color = (0, 255, 0)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label
                text = f"ID {sid} | {behavior} | {pose} | {risk:.2f}"
                cv2.putText(
                    frame,
                    text,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                # Store incident
                if risk >= Config.RISK_THRESHOLD_MED:
                    self.alert.log_event(frame, sid, behavior, risk)
                    incidents.append({
                        "frame": frame_idx,
                        "student_id": sid,
                        "behavior": behavior,
                        "pose": pose,
                        "risk": float(risk),
                    })

            writer.write(frame)

            frame_idx += 1
            if progress_callback:
                progress_callback(frame_idx, total_frames)

        cap.release()
        writer.release()

        return {
            "output_video": out_path,
            "total_frames": total_frames,
            "incidents": incidents
        }
