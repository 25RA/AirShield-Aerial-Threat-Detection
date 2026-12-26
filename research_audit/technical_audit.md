# AirShield — Complete Technical Research Audit

## 1. Executive Summary

**AirShield** is a prototype multimodal aerial threat detection and monitoring system combining acoustic classification, visual classification/detection, and rule-based decision-level fusion. A rigorous audit of the codebase reveals **two parallel, unintegrated implementations** within the repository:

1. **Flask Multimodal Command Center (`app.py`)**: A web application with a HTML/JS frontend (`templates/index.html`, `static/app.js`) that runs 3-class acoustic classification (`models/audio_model.pkl`, Random Forest), 4-class frame-level visual classification (`models/video_mobilenet.h5`, MobileNetV2), and deterministic rule-based fusion (`utils/fusion_engine.py`) with threat scoring, behavior analysis, and alert generation.
2. **Streamlit Detection & Tracking Prototype (`airshield_app.py`)**: A standalone Streamlit app that runs 1-class drone object detection and tracking (`models/Final_drone.pt`, **YOLO11n** with BoT-SORT) alongside a separate binary Random Forest audio classifier (`models/audio_drone_detector.pkl`) and 2D pixel-coordinate trajectory plotting, **without multimodal fusion**.

**Key Audit Finding on Metrics**: While `report.pdf` and `airshield_accuracy_comparison.png` report 86% (acoustic), 89% (visual), and 94% (fusion) accuracy, inspection of `fusion_accuracy_plot.py` confirms these values are **hardcoded illustrative figures**, not outputs from an evaluation pipeline. No saved test-set metrics, confusion matrices, or mAP logs currently exist in the repository.

---

## 2. Problem Statement

Unmanned Aerial Vehicles (UAVs) pose growing security and airspace monitoring challenges near sensitive infrastructure. Single-modality sensing has complementary failure modes: vision-based systems degrade under occlusion, small object scale, and poor lighting, while acoustic systems degrade under ambient noise and distance. AirShield explores combining independent acoustic and visual inference streams with transparent, rule-based threat scoring.

---

## 3. System Overview & Complete Codebase Inventory

| Component | File | Purpose | Implementation status | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Flask Backend API** | `app.py` | REST endpoints (`/`, `/detect/audio`, `/detect/video`, `/detect/fusion`) | **Implemented (with bug)** | `fuse_audio_video` is nested inside `if audio_file:`, breaking video-only fusion requests (`app.py:52-63`). |
| **Streamlit App** | `airshield_app.py` | Standalone UI for binary audio + YOLO11n video tracking + 2D plot | **Implemented (no fusion)** | Loads `audio_drone_detector.pkl` and `Final_drone.pt`; caps video at 300 frames. |
| **Audio Inference (Flask)** | `utils/audio_infer.py` | 40-MFCC extraction + 3-class RF inference (`conf >= 0.60`) | **Implemented** | Loads `models/audio_model.pkl` and `models/label_encoder.pkl`. |
| **Video Inference (Flask)** | `utils/video_infer.py` | Frame-by-frame MobileNetV2 classification + majority voting | **Implemented (classification only)** | Loads `models/video_mobilenet.h5`; no bounding-box detection or tracking; omits `confidence` in return dict. |
| **Multimodal Fusion** | `utils/fusion_engine.py` | Rule-based combination of audio & video classes | **Partially Implemented** | Only 2 explicit rules (`CONFIRMED DRONE THREAT`, `POSSIBLE STEALTH DRONE`); all else `INCONCLUSIVE`. |
| **Threat Scorer** | `utils/threat_scorer.py` | Weighted additive score (0–100) and threat level mapping | **Implemented** | Maps scores to `SAFE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`. |
| **Behavior Analyzer** | `utils/behavior_analyzer.py` | Frame-count and audio-confidence anomaly heuristics | **Implemented (heuristic)** | Uses `total_frames` (>200, >250, >300) as proxy for loitering/surveillance; no motion tracking. |
| **Alert Engine** | `utils/alert_engine.py` | Maps threat level to alert text and color | **Implemented (with bug)** | Missing `LOW` branch; `LOW` falls through to `UNKNOWN`. |
| **Flight Path Helper** | `utils/flight_path.py` | Plots `(x, y)` centers to `static/flight_path.png` | **Disconnected / Unused** | Not imported anywhere; `airshield_app.py` plots inline instead. |
| **Frontend Dashboard** | `templates/index.html`, `static/app.js`, `static/style.css` | Landing screen + 3-panel command center UI | **Implemented (with UI bug)** | `app.js:145` falls back to `0.8` (80%) for video confidence. |
| **Intro Page** | `templates/intro.html`, `static/intro.css` | Standalone intro splash page | **Disconnected / Broken** | No route in `app.py`; references `/static/airshield_logo.png` (actual path is `/static/images/airshield_logo.png`). |
| **Audio Training (3-class)** | `train_audio_model.py` | Trains 200-tree RF on `data/audio/` (90 WAVs) | **Implemented** | Produces `models/audio_model.pkl` & `models/label_encoder.pkl`. |
| **Audio Training (Binary)** | `train_audio.py` | Trains 100-tree RF using `audio_metadata_shuffled.csv` | **Unreproducible locally** | CSV metadata file is missing from `data/audio/`. |
| **Video Training (MobileNetV2)** | `train_video_mobilenet.py` | Trains MobileNetV2 on `video_frames/` (80/20 frame split) | **Implemented (leakage risk)** | Random frame split across extracted frames; produces `video_mobilenet.h5`. |
| **Frame Extractor** | `video_frames/extract_frames.py` | Extracts every 10th frame from `data/videos/` | **Implemented** | Populates `video_frames/` (8,805 images). |
| **Accuracy Plot Script** | `fusion_accuracy_plot.py` | Generates `airshield_accuracy_comparison.png` | **Illustrative / Hardcoded** | Hardcodes `[86, 89, 94]` directly in script. |
| **Trained Weights** | `models/Final_drone.pt`, `models/video_mobilenet.h5`, `models/audio_model.pkl`, `models/audio_drone_detector.pkl` | Pretrained/trained model artifacts | **Present** | Verified via `torch.load`, `h5py`, and `joblib.load`. |
| **Unused Weights** | `yolov8n.pt` (root & `models/`) | Standard 80-class COCO YOLOv8n | **Unused** | Not loaded by any script. |

---

## 4. Actual Implemented Functionality vs. Conceptual Claims

To maintain strict scientific accuracy, the following distinctions are critical:

- **Classification vs. Object Detection**:
  - `app.py` (`utils/video_infer.py`) performs **whole-frame image classification** using MobileNetV2 (4 classes: `airplane`, `bird`, `drone`, `helicopter`). It does **not** localize objects with bounding boxes.
  - `airshield_app.py` performs **object detection** using `Final_drone.pt` (YOLO11n, 1 class: `drone`), outputting bounding boxes (`xyxy`).
- **Object Detection vs. Object Tracking**:
  - `airshield_app.py` invokes `video_model.track(frame, persist=True, conf=0.5)` (BoT-SORT by default in Ultralytics), which assigns persistent track IDs across frames. However, `airshield_app.py` does not use the track IDs (`boxes.id`); it simply takes `boxes.xyxy[0]` (the first detected box) per frame.
  - `app.py` (`utils/video_infer.py`) performs **temporal majority voting** over frame classifications—this is temporal aggregation, not object tracking.
- **Rule-Based Fusion vs. Learned Fusion**:
  - `utils/fusion_engine.py` uses **hardcoded `if/elif/else` rules** and additive integer weights (`utils/threat_scorer.py`). There is no learned fusion model (no Bayesian network, meta-classifier, or cross-modal attention).
- **Pixel-Coordinate Trajectories vs. Geographical Tracking**:
  - `airshield_app.py` plots `(x_center, y_center)` in **2D image pixel coordinates** (`0..width`, `0..height` with inverted Y-axis). It does not perform camera calibration, depth estimation, or GPS/geographical coordinate mapping.

---

## 5. Model Architectures

| Artifact | Framework | Architecture | Input | Output |
| :--- | :--- | :--- | :--- | :--- |
| `models/Final_drone.pt` | PyTorch / Ultralytics | **YOLO11n** (`yolo11n.yaml`, C3k2 + SPPF + C2PSA) | BGR video frame (resized internally to 640×640) | Bounding boxes `xyxy`, confidence, class `{0: 'drone'}` |
| `models/video_mobilenet.h5` | TensorFlow / Keras | **MobileNetV2** (ImageNet, frozen) + GAP + Dropout(0.3) + Dense(128, ReLU) + Dropout(0.3) + Dense(4, Softmax) | `(224, 224, 3)` image | 4-class softmax probabilities (`airplane`, `bird`, `drone`, `helicopter`) |
| `models/audio_model.pkl` | scikit-learn | **RandomForestClassifier** (`n_estimators=200`) | `(1, 40)` mean MFCC vector | 3-class probabilities (`background`, `drone`, `helicopter`) |
| `models/audio_drone_detector.pkl` | scikit-learn | **RandomForestClassifier** (`n_estimators=100`) | `(1, 40)` mean MFCC vector | Binary prediction (`0`: Normal, `1`: Drone) |
| `yolov8n.pt` | PyTorch / Ultralytics | **YOLOv8n** (COCO pretrained, unused) | 640×640 image | 80 COCO classes |

---

## 6. Audio Processing Methodology

- **Flask Pipeline (`utils/audio_infer.py`, `train_audio_model.py`)**: Loads full audio at `sr=22050` Hz via `librosa.load`, extracts 40 MFCCs (`n_mfcc=40`), and averages across time (`np.mean(mfcc.T, axis=0)`) to produce a 40-dimensional feature vector. Applies `CONF_THRESHOLD = 0.60` on `predict_proba()`.
- **Streamlit Pipeline (`airshield_app.py`, `train_audio.py`)**: Loads first `duration=3` seconds at `sr=22050` Hz, computes 40 mean MFCCs, and calls `model.predict()` directly without a confidence threshold.

---

## 7. Video Processing, Object Detection, and Tracking

- **Flask Pipeline (`utils/video_infer.py`)**: Reads all frames via `cv2.VideoCapture`, resizes each to `224×224`, applies `mobilenet_v2.preprocess_input` (without BGR→RGB conversion), and collects votes for frames with `max_prob >= 0.60`. Requires `top_count / len(frame_votes) >= 0.65` (`VOTE_RATIO`).
- **Streamlit Pipeline (`airshield_app.py`)**: Reads up to `max_frames = 300`, runs `YOLO('models/Final_drone.pt').track(frame, persist=True, conf=0.5)` (default BoT-SORT tracker), plots bounding boxes, and records the pixel center of the first bounding box per frame.

---

## 8. Multimodal Fusion, Threat Assessment & Alert Generation

In `utils/fusion_engine.py`, `fuse_audio_video(audio_result, video_result)` executes sequentially:
1. **Fusion Decision**: `CONFIRMED DRONE THREAT` (both `drone`), `POSSIBLE STEALTH DRONE` (video `drone`, audio conf `< 0.6`), or `INCONCLUSIVE`.
2. **Threat Score (`utils/threat_scorer.py`)**: `min(100, audio_pts[0..30] + video_pts[0,20,40] + agreement_pts[0,20] + duration_pts[0,10])`.
3. **Behavior Analysis (`utils/behavior_analyzer.py`)**: Assigns anomaly points based on `total_frames` (>200, >250, >300) and `audio.confidence < 0.6`.
4. **Alert Generation (`utils/alert_engine.py`)**: Maps `SAFE`, `MEDIUM`, `HIGH`, `CRITICAL` to UI alert banners (`LOW` is unmapped and returns `UNKNOWN`).

---

## 9. Dataset Inventory

| Directory | Contents | Count | Notes |
| :--- | :--- | :--- | :--- |
| `data/audio/` | `.wav` files in 3 subfolders | **90 files** (`background`: 30, `drone`: 30, `helicopter`: 30) | Used by `train_audio_model.py`. Missing `audio_metadata_shuffled.csv` needed by `train_audio.py`. |
| `data/videos/` | `.mp4` files in 4 subfolders | **570 files** (`airplane`: 118, `bird`: 102, `drone`: 228, `helicopter`: 122) | Source videos for frame extraction. |
| `video_frames/` | `.jpg` frames (1 every 10 frames) | **8,805 images** (`airplane`: 1,832, `bird`: 1,587, `drone`: 3,506, `helicopter`: 1,880) | Extracted by `video_frames/extract_frames.py`; used by `train_video_mobilenet.py`. |
| `uploads/` | Test audio/video samples | 52 files (`.wav`, `.mp4`) | Contains sample inputs from prior Flask runs. |
| `runs/detect/predict_web/` | Saved YOLO output video | 1 file (`V_DRONE_054.avi`) | Evidence of a prior YOLO inference run. |

*External Training Data Note*: `models/Final_drone.pt` checkpoint metadata references `/content/Drones-4/data.yaml` (and `/content/drive/MyDrive/Drone/yolo11n.pt`), which are external paths not present in this repository; their provenance and split details are not established locally. Similarly, `train_audio.py` references `data/audio/audio_metadata_shuffled.csv`, which is absent from `data/audio/`.

---

## 10. Existing Experimental Results & Reproducibility Summary

- **Verified Outputs**: Qualitative UI screenshots in `1.jpg`, `2.jpg`, and `report.pdf` (Figs 1, 3, 4) show single-sample runs (e.g., `V_DRONE_087.mp4` + drone audio → Threat Score 97/100; `HELICOPTER_002.wav` → `helicopter` 89.00%; `V_DRONE_002.mp4` → `drone` 301 frames).
- **Unverified / Illustrative Figures**: `airshield_accuracy_comparison.png` (86% / 89% / 94%) is generated by hardcoded values in `fusion_accuracy_plot.py`.
- **Missing Metrics**: No Precision, Recall, F1, mAP, ROC-AUC, confusion matrices, or latency benchmarks exist in the repository. See [metrics_inventory.md](metrics_inventory.md) and [improvement_checklist.md](improvement_checklist.md) for full tables.

---

## 11. Current Limitations & Recommended Research Improvements

1. **Fragmented Architecture**: Object detection/tracking (`airshield_app.py`) and multimodal fusion (`app.py`) are not connected.
2. **Frame-Level Data Leakage**: `train_video_mobilenet.py` splits extracted frames randomly rather than grouping by source video.
3. **Lack of Quantitative Evaluation**: No held-out test suite or standard detection/classification metrics are logged.
4. **Heuristic Behavior & Fusion**: Behavior analysis relies on frame count rather than spatial trajectory kinematics; fusion uses fixed thresholds rather than calibrated probabilities.

---

## 12. Research Positioning for IISc VISTA Lab (Computer Vision for Indian Traffic)

1. **Strongest Existing Contributions**:
   - End-to-end multimodal prototype combining acoustic (MFCC + Random Forest) and visual (MobileNetV2 / YOLO11n) pipelines with an explainable, rule-based decision dashboard.
   - Multi-class aerial dataset curation (570 videos → 8,805 extracted frames across 4 classes; 90 audio clips across 3 classes) and custom YOLO11n training for small-object (`drone`) detection.
2. **Demonstrated Computer Vision Experience**:
   - Transfer learning with MobileNetV2 (`train_video_mobilenet.py`), temporal vote aggregation (`utils/video_infer.py`), YOLO11n object detection and BoT-SORT tracking (`airshield_app.py`), and OpenCV frame extraction/processing.
3. **Demonstrated Dataset & ML Engineering Experience**:
   - Automated video-to-frame sampling (`extract_frames.py`), acoustic MFCC feature engineering (`librosa`), scikit-learn Random Forest training/serialization (`joblib`), and RESTful ML serving via Flask and Streamlit.
4. **Technical Questions an IISc Researcher Could Ask**:
   - *Why does `train_video_mobilenet.py` split by frame instead of by video ID, and how would frame-level correlation affect validation accuracy?*
   - *Why did you use whole-frame classification (MobileNetV2) in the Flask pipeline when drones occupy <5% of pixels, instead of integrating your YOLO11n detector?*
   - *How do you handle asynchronous or uncalibrated modality confidences in your fusion engine, and why does `fusion_accuracy_plot.py` contain hardcoded numbers?*
   - *What is the difference between BoT-SORT and ByteTrack, and how would you extract real kinematic features (velocity, loitering) from tracklets?*
5. **Weaknesses a Reviewer Might Notice**:
   - Discrepancy between `report.pdf` claims (deep learning audio, 94% fusion accuracy) and actual code (Random Forest audio, hardcoded plot values).
   - Missing quantitative evaluation (mAP, F1, confusion matrices) and frame-level train/val leakage.
   - Two disconnected apps (`app.py` vs. `airshield_app.py`) and minor bugs (`app.py` nesting, `app.js` 80% fallback).
6. **Most Important Future Improvements**:
   - Unified YOLO11n + BoT-SORT + Audio Fusion pipeline with video-level `GroupShuffleSplit` and a rigorous `evaluate.py` benchmark (mAP, F1, FPS).
7. **Two Honest Resume Bullet Suggestions** (accurate, verifiable, no fabricated metrics):
   - *Built **AirShield**, a multimodal aerial surveillance prototype integrating MFCC-based Random Forest acoustic classification (40 features, 3 classes) and MobileNetV2/YOLO11n visual pipelines with a rule-based threat-scoring Flask dashboard.*
   - *Curated a 4-class aerial video dataset (570 videos, 8,805 sampled frames) and trained a custom single-class YOLO11n detector (`640×640`, 150 epochs) with BoT-SORT tracking and 2D pixel-trajectory visualization in Streamlit.*
