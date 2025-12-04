import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import numpy as np
import cv2

from config import Config
import timm

class BehaviorAnalyzer:
    def __init__(self):
        self.model = timm.create_model(
            "rexnet_150",
            pretrained=False,
            num_classes=5
        )
        self.model.load_state_dict(torch.load(
            Config.REXNET_MODEL_PATH,
            map_location="cpu"
        ))
        self.model.eval()

        self.classes = [
            "normal act",
            "looking friend",
            "giving object",
            "giving code",
            "cheating"
        ]

        self.transform = T.Compose([
            T.Resize((64, 64)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def classify_behavior(self, face_bgr):
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        tensor = self.transform(pil).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(tensor)
            prob = F.softmax(logits, dim=1)[0]

        idx = prob.argmax().item()
        return self.classes[idx], float(prob[idx])

    def risk_score(self, behavior, pose, phone_near):
        score = 0.0

        if phone_near:
            score += 0.5

        if behavior in ["giving code", "giving object"]:
            score += 0.4

        if behavior == "cheating":
            score += 0.7

        if pose in ["looking_left", "looking_right"]:
            score += 0.25
        if pose == "looking_down":
            score += 0.35

        return min(score, 1.0)
