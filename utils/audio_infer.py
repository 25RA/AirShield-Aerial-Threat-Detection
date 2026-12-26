import os
import numpy as np
import librosa
import joblib

# ---------- PATH FIX ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "audio_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")

# Load once
model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

CONF_THRESHOLD = 0.60
# --------------------------------


def predict_audio(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=22050)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, -1)

        probs = model.predict_proba(mfcc_mean)[0]
        pred_index = np.argmax(probs)
        pred_confidence = float(probs[pred_index])

        predicted_class = label_encoder.inverse_transform([pred_index])[0]

        # DECISION LOGIC
        if pred_confidence < CONF_THRESHOLD:
            final_class = "unknown"
        else:
            final_class = predicted_class

        return {
            "class": final_class,
            "confidence": round(pred_confidence, 3)
        }

    except Exception as e:
        return {"error": str(e)}
