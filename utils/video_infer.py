# utils/video_infer.py

import cv2
import numpy as np
import os
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from collections import Counter

# ===================== CONFIG =====================
IMG_SIZE = 224
CONF_THRESHOLD = 0.60      # frame confidence threshold
VOTE_RATIO = 0.65          # % frames needed to decide class

MODEL_PATH = "models/video_mobilenet.h5"
ENCODER_PATH = "models/video_label_encoder.pkl"

# ===================== LOAD MODEL =====================
model = load_model(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ===================== MAIN FUNCTION =====================
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return {"error": "Video could not be opened"}

    frame_votes = []
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        # Resize & preprocess
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)

        preds = model.predict(img, verbose=0)
        conf = float(np.max(preds))
        cls_idx = int(np.argmax(preds))

        if conf >= CONF_THRESHOLD:
            cls = label_encoder.inverse_transform([cls_idx])[0]
            frame_votes.append(cls)

    cap.release()

    # ===================== DECISION LOGIC =====================
    if len(frame_votes) == 0:
        final_class = "unknown"
    else:
        vote_counts = Counter(frame_votes)
        top_class, top_count = vote_counts.most_common(1)[0]

        if (top_count / len(frame_votes)) >= VOTE_RATIO:
            final_class = top_class
        else:
            final_class = "unknown"

    # ===================== THREAT MAPPING =====================
    threat_map = {
        "drone": "HIGH",
        "helicopter": "HIGH",
        "airplane": "SAFE",
        "bird": "SAFE",
        "unknown": "UNKNOWN"
    }

    threat_level = threat_map.get(final_class, "UNKNOWN")

    return {
        "final_class": final_class,
        "threat_level": threat_level,
        "detected_objects": list(set(frame_votes)) if frame_votes else [],
        "total_frames": total_frames
    }
