# AirShield: A Multimodal AI-Based Aerial Threat Detection and Monitoring System

**AirShield** is a multimodal aerial surveillance and threat assessment prototype that combines **acoustic intelligence** (MFCC spectral features + Random Forest) with **visual surveillance** (MobileNetV2 frame classification and YOLO11n object detection/tracking) to classify aerial objects (`drone`, `helicopter`, `airplane`, `bird`) and compute interpretable, rule-based threat assessments.

---

## 1. Problem Statement & Motivation

Small, low-altitude Unmanned Aerial Vehicles (UAVs) present growing security and airspace monitoring challenges near sensitive infrastructure. Single-modality sensing suffers from complementary failure modes: vision-based models degrade under occlusion, small object scale, and poor lighting, whereas acoustic models degrade under ambient noise and distance. AirShield explores **decision-level multimodal fusion** with transparent, rule-based threat scoring to support human-in-the-loop monitoring.

---

## 2. Implemented Capabilities

The repository contains **two separate, unintegrated application stacks**:

### Stack A — Flask Multimodal Command Center (`app.py`)
- **Acoustic Intelligence (`POST /detect/audio`)**: Classifies uploaded audio (`.wav`, `.mp3`) into `background`, `drone`, or `helicopter` (or `unknown` below `0.60` confidence) using 40 MFCC features and a 200-tree Random Forest (`models/audio_model.pkl`).
- **Visual Surveillance (`POST /detect/video`)**: Performs whole-frame image classification (`airplane`, `bird`, `drone`, `helicopter`) using MobileNetV2 (`models/video_mobilenet.h5`) with temporal majority voting (`VOTE_RATIO = 0.65`, frame confidence `>= 0.60`).
- **Rule-Based Multimodal Fusion (`POST /detect/fusion`)**: Combines audio and video predictions via deterministic rules (`utils/fusion_engine.py`), computes an additive threat score (`0–100`, `utils/threat_scorer.py`), evaluates frame-count-based behavior heuristics (`utils/behavior_analyzer.py`), and generates severity alerts (`utils/alert_engine.py`).

### Stack B — Streamlit Detection & Tracking Prototype (`airshield_app.py`)
- **Binary Audio Classification**: Classifies uploaded `.wav` clips (first 3 seconds) into `Drone Detected` or `Normal (Non-Drone)` using a 100-tree Random Forest (`models/audio_drone_detector.pkl`).
- **YOLO11n Object Detection & BoT-SORT Tracking**: Runs frame-by-frame drone detection (`models/Final_drone.pt`, single class `drone`, `conf=0.5`, capped at 300 frames) with Ultralytics' default **BoT-SORT** tracker (`model.track(frame, persist=True)`).
- **2D Pixel-Coordinate Trajectory Plot**: Captures `(x_center, y_center)` of the primary detected bounding box in image pixel coordinates and renders a 2D Matplotlib trajectory plot. *(Note: This stack does not perform audio-video fusion.)*

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Flask["Stack A: Flask Multimodal Dashboard (app.py)"]
        UI["Web UI (templates/index.html + static/app.js)"] -->|"HTTP POST (Audio / Video)"| API["Flask REST API (app.py)"]
        API --> AUD["Audio Inference (utils/audio_infer.py)\nMFCC-40 + RF (200 trees, 3 classes)"]
        API --> VID["Video Inference (utils/video_infer.py)\nMobileNetV2 (4 classes) + Majority Vote"]
        AUD --> FUS["Rule-Based Fusion (utils/fusion_engine.py)"]
        VID --> FUS
        FUS --> SCR["Threat Scorer (utils/threat_scorer.py)"]
        FUS --> BEH["Behavior Analyzer (utils/behavior_analyzer.py)"]
        SCR --> ALT["Alert Engine (utils/alert_engine.py)"]
        ALT -->|"Alert & Threat JSON"| API
        BEH -->|"Behavior JSON"| API
        API -->|"Threat Assessment & Alert Response"| UI
    end

    subgraph Streamlit["Stack B: Streamlit Prototype (airshield_app.py)"]
        SUI["Streamlit UI"] --> SAUD["Binary Audio RF (100 trees, 2 classes)"]
        SUI --> SVID["YOLO11n Detector & BoT-SORT Tracker\n(models/Final_drone.pt, 1 class: drone)"]
        SVID --> PLOT["2D Pixel-Coordinate Trajectory Plot"]
    end
```

Detailed pipeline diagrams for video, audio, fusion, and application layers are available in [research_audit/architecture.md](research_audit/architecture.md).

---

## 4. Pipeline Details

### Video Pipelines (Separate)
- **MobileNetV2 Frame Classifier (`utils/video_infer.py`, Stack A)**: Resizes each frame to `224×224`, applies `mobilenet_v2.preprocess_input`, filters predictions at `CONF_THRESHOLD = 0.60`, and aggregates frame votes (`VOTE_RATIO = 0.65`). This is **image classification**, not bounding-box detection or tracking.
- **YOLO11n Detector & BoT-SORT Tracker (`airshield_app.py`, Stack B)**: Loads `models/Final_drone.pt` (`yolo11n.yaml`, trained at `640×640` for 150 epochs) and runs `model.track(frame, persist=True, conf=0.5)` for up to 300 frames. Tracking is invoked via Ultralytics' default BoT-SORT configuration; tracking metrics (MOTA, IDF1, HOTA) have not been evaluated.

### Audio Pipelines (Separate)
- **3-Class Classifier (`utils/audio_infer.py`, Stack A)**: Loads full audio at `22,050 Hz`, computes `n_mfcc=40` averaged over time, and classifies into `background`, `drone`, or `helicopter` (`CONF_THRESHOLD = 0.60`).
- **Binary Classifier (`airshield_app.py`, Stack B)**: Loads the first 3 seconds at `22,050 Hz`, computes 40 mean MFCCs, and predicts `0` (Normal) or `1` (Drone) without a confidence threshold.

### Rule-Based Multimodal Fusion (`utils/fusion_engine.py`, Stack A)
- **Fusion Rules**:
  - `CONFIRMED DRONE THREAT` (`VERY HIGH`): Audio and video both predict `drone`.
  - `POSSIBLE STEALTH DRONE` (`MEDIUM`): Video predicts `drone` while audio confidence `< 0.60`.
  - `INCONCLUSIVE` (`UNKNOWN`): All other combinations.
- **Threat Scoring (`utils/threat_scorer.py`)**: Additive score `0–100` combining audio confidence (max 30), video class (max 40), modality agreement (+20), and sustained frame count `> 200` (+10).

---

## 5. Model Specifications

| Model Artifact | Framework | Architecture | Classes | Used In |
| :--- | :--- | :--- | :--- | :--- |
| `models/Final_drone.pt` | PyTorch / Ultralytics | YOLO11n (`yolo11n.yaml`) | `drone` (1) | `airshield_app.py` |
| `models/video_mobilenet.h5` | TensorFlow / Keras | MobileNetV2 + GAP + Dense(128) + Dense(4) | `airplane`, `bird`, `drone`, `helicopter` | `utils/video_infer.py` (`app.py`) |
| `models/audio_model.pkl` | scikit-learn | RandomForestClassifier (200 trees, 40 MFCCs) | `background`, `drone`, `helicopter` | `utils/audio_infer.py` (`app.py`) |
| `models/audio_drone_detector.pkl` | scikit-learn | RandomForestClassifier (100 trees, 40 MFCCs) | `0` (Normal), `1` (Drone) | `airshield_app.py` |

---

## 6. Dataset Inventory

| Location | Contents | Count | Notes |
| :--- | :--- | :--- | :--- |
| `data/audio/` | `.wav` clips (3 folders) | **90 files** (`background`: 30, `drone`: 30, `helicopter`: 30) | Used by `train_audio_model.py`. |
| `data/videos/` | `.mp4` clips (4 folders) | **570 files** (`airplane`: 118, `bird`: 102, `drone`: 228, `helicopter`: 122) | Source videos for frame extraction. |
| `video_frames/` | `.jpg` frames (every 10th frame) | **8,805 images** (`airplane`: 1,832, `bird`: 1,587, `drone`: 3,506, `helicopter`: 1,880) | Extracted via `video_frames/extract_frames.py`; used by `train_video_mobilenet.py`. |
| `uploads/` | Sample test `.wav` / `.mp4` files | **52 files** | Sample inputs from prior runs. |
| External (YOLO11n) | `/content/Drones-4/data.yaml` | Not in repo | Referenced in `models/Final_drone.pt` checkpoint metadata; provenance and splits are not established by this repository. |
| External (Legacy Audio) | `audio_metadata_shuffled.csv` | Not in repo | Referenced by `train_audio.py` (missing locally). |

---

## 7. Qualitative Demonstration Outputs (Illustrative)

The screenshots below show qualitative output from a single demonstration run of the Flask Multimodal Command Center (`app.py`) on `V_DRONE_087.mp4` paired with drone audio:

- **Input Media Selection (`V_DRONE_087.mp4`)**:

  ![Multimodal Fusion Input](1.jpg)

- **Threat Assessment Output (Threat Score: 97/100, CRITICAL)**:

  ![Multimodal Fusion Threat Assessment Output](2.jpg)

> **Evaluation Status Note**: Formal held-out quantitative benchmarks (Precision, Recall, F1, mAP@0.5, ROC-AUC, confusion matrices, and inference latency) are **not yet available** in this repository. The chart `airshield_accuracy_comparison.png` (generated by `fusion_accuracy_plot.py`) contains hardcoded illustrative values (`86%`, `89%`, `94%`) and is **not** an empirical evaluation result. See [research_audit/metrics_inventory.md](research_audit/metrics_inventory.md) for the full metrics audit.

---

## 8. Installation & Running the Applications

All required dependencies (`flask`, `opencv-python`, `numpy`, `tensorflow`, `scikit-learn`, `matplotlib`, `ultralytics`, `librosa`, `torch`, `streamlit`, `joblib`, and `pandas`) are listed in `requirements.txt`.

```bash
python -m venv venv
# Windows: venv\Scripts\activate | Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### Option A: Run the Streamlit Prototype (YOLO11n Detection/Tracking + Binary Audio)
```bash
streamlit run airshield_app.py
```

### Option B: Run the Flask Multimodal Command Center
```bash
python app.py
```
Open `http://127.0.0.1:5000` in a browser.

---

## 9. Limitations & Future Research Directions

### Known Limitations
- **Unintegrated Stacks**: YOLO11n detection/tracking (`airshield_app.py`) and multimodal fusion (`app.py`) are separate applications.
- **Data Leakage in Frame Classifier**: `train_video_mobilenet.py` splits `video_frames/` randomly at the frame level rather than grouping by source video ID.
- **Heuristic Behavior & Fusion**: Behavior analysis relies on frame counts (`>200`, `>250`, `>300`) rather than spatial-temporal tracklet kinematics; fusion uses fixed thresholds rather than calibrated probabilities.
- **Minor Flask Pipeline Bugs**: `/detect/fusion` in `app.py` nests video processing inside `if audio_file:` (failing if audio is omitted); `utils/alert_engine.py` does not handle the `LOW` threat level; `static/app.js` uses an `80%` fallback for video confidence because `utils/video_infer.py` does not return a `confidence` key.
- **Trajectory Scope**: `airshield_app.py` plots 2D image pixel coordinates, not calibrated real-world or geographical trajectories.

### Future Research Directions
1. Unify YOLO11n + BoT-SORT tracking with the multimodal fusion backend.
2. Compute kinematic features (velocity, loitering radius, dwell time) from persistent tracker IDs.
3. Implement video-grouped cross-validation and a dedicated evaluation suite reporting mAP, F1-score, ROC-AUC, confusion matrices, and FPS/latency.

---

## 10. Supporting Audit Documentation

- [research_audit/architecture.md](research_audit/architecture.md) — Detailed Mermaid system and pipeline diagrams.
- [research_audit/technical_audit.md](research_audit/technical_audit.md) — Complete codebase inventory and technical audit.
- [research_audit/metrics_inventory.md](research_audit/metrics_inventory.md) — Model specifications and verified vs. unverified metrics.
- [research_audit/improvement_checklist.md](research_audit/improvement_checklist.md) — Reproducibility issues and prioritized engineering roadmap.

---

## 11. References & Attribution

- Ultralytics YOLO11 / YOLOv8 (`ultralytics`)
- MobileNetV2 (Sandler et al., CVPR 2018; `tensorflow.keras.applications`)
- Librosa MFCC feature extraction (`librosa`)
- Author: Aanchal Rajawat, IIIT Naya Raipur
