import mediapipe as mp
import numpy as np

class HeadPoseDetector:
    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.idx_left_eye = 33
        self.idx_right_eye = 263
        self.idx_nose = 1
        self.idx_mouth = 13
        self.idx_forehead = 10

    def detect_pose(self, face_bgr):
        if face_bgr is None or face_bgr.size == 0:
            return "unknown"

        h, w = face_bgr.shape[:2]
        rgb = face_bgr[:, :, ::-1]

        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return "unknown"

        lm = res.multi_face_landmarks[0].landmark

        left = np.array([lm[self.idx_left_eye].x * w, lm[self.idx_left_eye].y * h])
        right = np.array([lm[self.idx_right_eye].x * w, lm[self.idx_right_eye].y * h])
        nose = np.array([lm[self.idx_nose].x * w, lm[self.idx_nose].y * h])
        forehead = np.array([lm[self.idx_forehead].x * w, lm[self.idx_forehead].y * h])

        if left[0] - right[0] > 20:
            return "looking_right"
        if right[0] - left[0] > 20:
            return "looking_left"

        if nose[1] - forehead[1] > 25:
            return "looking_down"

        return "center"
