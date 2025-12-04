# from deep_sort_realtime.deepsort_tracker import DeepSort

# class PersonTracker:
#     def __init__(self):
#         self.tracker = DeepSort(
#             max_age=20,
#             n_init=2,
#             max_iou_distance=0.7,
#             nn_budget=100,
#             embedder="mobilenet",
#             half=True
#         )

#     def update(self, frame, detections):
#         det_list = []
#         for d in detections:
#             if d["label"] != "person":
#                 continue

#             x1, y1, x2, y2 = d["bbox"]
#             det_list.append(([x1, y1, x2 - x1, y2 - y1], d["confidence"], d["label"]))

#         tracks = self.tracker.update_tracks(det_list, frame=frame)
#         output = []

#         for t in tracks:
#             if not t.is_confirmed():
#                 continue

#             x1, y1, x2, y2 = map(int, t.to_ltrb())
#             output.append({
#                 "id": t.track_id,
#                 "bbox": [x1, y1, x2, y2]
#             })

#         return output

# detectors/person_tracker.py
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class PersonTracker:
    def __init__(self):
        # More stable and smoother tracking parameters
        self.tracker = DeepSort(
            max_age=25,                 # allow identity to persist a bit longer
            n_init=3,                   # require more consistent detections
            max_iou_distance=0.7,
            nn_budget=100,
            embedder="mobilenet",
            embedder_gpu=True,
            half=True,
        )

    def update(self, frame, detections):
        """
        detections format expected:
        [
            { "bbox": [x1,y1,x2,y2], "confidence": 0.90, "label": "person" },
            ...
        ]
        """

        det_list = []

        for det in detections:
            if det["label"] != "person":
                continue

            x1, y1, x2, y2 = det["bbox"]
            
            # Clean bounding boxes
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            det_list.append(([x1, y1, w, h], det["confidence"], det["label"]))

        # Update DeepSORT
        tracks = self.tracker.update_tracks(det_list, frame=frame)

        output = []

        for track in tracks:
            if not track.is_confirmed():
                continue

            l, t, r, b = track.to_ltrb()

            # Smooth bounding boxes (reduce jitter)
            bbox = [
                int((l + r) / 2 - (r - l) * 0.48),
                int((t + b) / 2 - (b - t) * 0.48),
                int((l + r) / 2 + (r - l) * 0.48),
                int((t + b) / 2 + (b - t) * 0.48),
            ]

            output.append({
                "id": track.track_id,
                "bbox": bbox
            })

        return output
