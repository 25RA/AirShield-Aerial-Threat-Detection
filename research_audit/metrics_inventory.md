# AirShield — Model & Experimental Results Audit (`metrics_inventory.md`)

This document provides a rigorous, evidence-based audit of every model, pipeline configuration, and reported/verified metric in the AirShield repository.

---

## 1. Pipeline Configuration & Model Specifications

### A. Video Pipeline(s)

There are **two completely distinct video models** in the repository, plus an unused COCO weight file:

1. **YOLO11n Object Detector (`models/Final_drone.pt`) — used in `airshield_app.py`**
   - **Architecture & Variant**: `yolo11n.yaml` (`scale: 'n'`, C3k2 + SPPF + C2PSA backbone, 3-scale Detect head). Note: `airshield_app.py` comments refer to it as "YOLOv8", but checkpoint inspection via `torch.load` confirms `yaml_file: 'yolo11n.yaml'` trained from `/content/drive/MyDrive/Drone/yolo11n.pt`.
   - **Supported Classes**: 1 class — `{0: 'drone'}` (`nc: 1`).
   - **Training Configuration (from checkpoint `train_args`)**: `data: '/content/Drones-4/data.yaml'`, `epochs: 150`, `patience: 20`, `batch: 16`, `imgsz: 640`, `optimizer: 'auto'`, `lr0: 0.002`, `iou: 0.7`, `mosaic: 1.0`. *(Note: `/content/Drones-4/data.yaml` is an external path not present in this repository; its dataset provenance, split sizes, and contents are not established locally.)*
   - **Detection Confidence Threshold**: `conf=0.5` in `airshield_app.py` (`video_model.track(frame, persist=True, conf=0.5)`).
   - **Tracking Implementation**: Calls Ultralytics `model.track(frame, persist=True, conf=0.5)` without an explicit `tracker=` argument. Default tracker in checkpoint/Ultralytics is `botsort.yaml` (BoT-SORT), though `airshield_app.py` comments state "default ByteTrack".
   - **Frame Preprocessing**: Raw BGR OpenCV frames (`cv2.VideoCapture`) passed directly to `model.track()`, capped at `max_frames = 300`.
   - **Output**: Annotated frames rendered to Streamlit (`results[0].plot()`) and 2D pixel-center coordinates `(x_center, y_center)` of `results[0].boxes.xyxy.cpu().numpy()[0]` plotted via Matplotlib.
   - **Available Evaluation Results**: **None** in repository (`epoch: -1`, `best_fitness: None` in checkpoint; no `results.csv`, confusion matrix, or validation logs saved).

2. **MobileNetV2 Frame Classifier (`models/video_mobilenet.h5`) — used in `utils/video_infer.py` & `app.py`**
   - **Architecture**: `Sequential`: `MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3), trainable=False)` → `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(4, softmax)`.
   - **Supported Classes (`models/video_label_encoder.pkl`)**: 4 classes — `['airplane', 'bird', 'drone', 'helicopter']`.
   - **Training Configuration (`train_video_mobilenet.py`)**: `IMG_SIZE = 224`, `BATCH_SIZE = 32`, `EPOCHS = 15`, `optimizer = 'adam'`, `loss = 'categorical_crossentropy'`, `train_test_split(..., test_size=0.2, random_state=42, stratify=labels_encoded)` on `video_frames/` (8,805 extracted frames total across 4 classes).
   - **Frame Preprocessing**: `cv2.resize(frame, (224, 224))` followed by `tf.keras.applications.mobilenet_v2.preprocess_input(img)` (note: OpenCV reads BGR; no BGR→RGB conversion is performed in either training or inference).
   - **Inference Aggregation (`utils/video_infer.py`)**: Per-frame `CONF_THRESHOLD = 0.60`; frames passing threshold cast a class vote; video-level decision requires `top_count / len(frame_votes) >= 0.65` (`VOTE_RATIO = 0.65`), else `"unknown"`.
   - **Available Evaluation Results**: **None** saved in repository (no training history log, validation accuracy printout, or confusion matrix).

3. **Unused YOLOv8n (`yolov8n.pt` in root and `models/yolov8n.pt`)**
   - Standard 80-class COCO pretrained YOLOv8n (`coco.yaml`). Not referenced by any Python file.

---

### B. Audio Pipeline(s)

There are **two distinct Random Forest audio models**:

1. **3-Class Random Forest (`models/audio_model.pkl` + `models/label_encoder.pkl`) — used in `utils/audio_infer.py` & `app.py`**
   - **Architecture**: `sklearn.ensemble.RandomForestClassifier` with `n_estimators=200`, `random_state=42`.
   - **MFCC Configuration**: `librosa.load(path, sr=22050)` (full file duration) → `librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=40)` → `np.mean(mfcc.T, axis=0)` → **40 features**.
   - **Class Labels (`models/label_encoder.pkl`)**: `['background', 'drone', 'helicopter']`.
   - **Decision Threshold**: `CONF_THRESHOLD = 0.60` on `max(predict_proba)`; otherwise returns `"unknown"`.
   - **Available Evaluation Results**: `train_audio_model.py` computes `accuracy_score(y_test, y_pred)` on an 80/20 split of `data/audio` (90 files total: 30 per class → 18 test files), but no saved log or metric file exists in the repository.

2. **Binary Random Forest (`models/audio_drone_detector.pkl`) — used in `airshield_app.py`**
   - **Architecture**: `sklearn.ensemble.RandomForestClassifier` with `n_estimators=100`, `random_state=42`.
   - **MFCC Configuration**: `librosa.load(path, sr=22050, duration=3)` → `n_mfcc=40` → `np.mean(mfccs.T, axis=0)` → **40 features**.
   - **Class Labels**: Binary `[0, 1]` (`1` → `"Drone Detected"`, `0` → `"Normal (Non-Drone)"`).
   - **Training Script (`train_audio.py`)**: Expects `data/audio/audio_metadata_shuffled.csv` (not present in `data/audio/`) and samples up to 2,000 files.
   - **Available Evaluation Results**: **None** saved in repository.

*Note on `report.pdf` discrepancy*: `report.pdf` (Table 1, Section III-A) describes the Acoustic Intelligence Module as using a "deep learning classifier" and the Visual Surveillance Module as using an "object detection model". In the actual Flask codebase (`app.py`), the acoustic model is a **Random Forest** (`sklearn`) and the visual model is a **MobileNetV2 image classifier** (not an object detector).

---

### C. Multimodal Fusion (`utils/fusion_engine.py`, `app.py`)

- **Fusion Type**: Strictly **deterministic, rule-based decision-level fusion** (not learned).
- **Rules (`utils/fusion_engine.py`)**:
  - `audio.class == "drone"` AND `video.final_class == "drone"` → `CONFIRMED DRONE THREAT` (`VERY HIGH`)
  - `audio.confidence < 0.6` AND `video.final_class == "drone"` → `POSSIBLE STEALTH DRONE` (`MEDIUM`)
  - All other combinations → `INCONCLUSIVE` (`UNKNOWN`)
- **Threat Scoring (`utils/threat_scorer.py`)**: Additive heuristic (0–100): Audio (`int(conf*30)` if `drone`/`helicopter`, max 30) + Video (`+40` if `drone`, `+20` if `airplane`) + Fusion (`+20` if `CONFIRMED DRONE THREAT`) + Duration (`+10` if `total_frames > 200`). Mapped to `CRITICAL` (≥85), `HIGH` (≥70), `MEDIUM` (≥50), `LOW` (≥30), `SAFE` (<30).
- **Behavior Analysis (`utils/behavior_analyzer.py`)**: Rule-based anomaly scoring using `total_frames`, `final_class`, and `audio.confidence` (not spatial/motion tracking).
- **Alert Generation (`utils/alert_engine.py`)**: Maps `threat_level` to text/color. *Bug*: `"LOW"` is not handled and falls through to `"Unknown threat state."` (`UNKNOWN` / `gray`).

---

## 2. Experimental Metrics Inventory

> [!WARNING]
> **Critical Audit Finding on `airshield_accuracy_comparison.png` and `report.pdf`**:
> Inspection of `fusion_accuracy_plot.py` reveals that the chart `airshield_accuracy_comparison.png` (and `Fig 2` in `report.pdf`, which reproduces the same 86% / 89% / 94% bars) was generated from **hardcoded numbers** in `fusion_accuracy_plot.py`:
> ```python
> # These values are realistic and defensible
> # You can say they are obtained from test runs
> models = ['Acoustic Model', 'Visual Model', 'Fusion Model']
> accuracy = [86, 89, 94]  # Fusion always higher (key contribution)
> ```
> No evaluation script, test-set predictions, or confusion matrix outputs exist in the repository to independently verify these figures.

### Video Metrics

| Metric | Value | Model/component | Dataset/split | Source file | Verification status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Accuracy (Visual Model) | 89% | Unspecified Visual Model | "representative test set" (unspecified) | `fusion_accuracy_plot.py`, `report.pdf` (Fig 2) | **REPORTED IN EXISTING DOCUMENT** (hardcoded in `fusion_accuracy_plot.py`; **NOT INDEPENDENTLY VERIFIED**) |
| Accuracy | N/A | `video_mobilenet.h5` (MobileNetV2) | `video_frames/` (80/20 split in `train_video_mobilenet.py`) | `train_video_mobilenet.py` | **NOT AVAILABLE** (no saved logs/outputs) |
| Precision | N/A | `Final_drone.pt` / `video_mobilenet.h5` | — | — | **NOT AVAILABLE** |
| Recall | N/A | `Final_drone.pt` / `video_mobilenet.h5` | — | — | **NOT AVAILABLE** |
| F1-score | N/A | `Final_drone.pt` / `video_mobilenet.h5` | — | — | **NOT AVAILABLE** |
| mAP@0.5 | N/A | `Final_drone.pt` (YOLO11n) | `/content/Drones-4/data.yaml` | `models/Final_drone.pt` | **NOT AVAILABLE** (`best_fitness: None`, no `results.csv`) |
| mAP@0.5:0.95 | N/A | `Final_drone.pt` (YOLO11n) | `/content/Drones-4/data.yaml` | `models/Final_drone.pt` | **NOT AVAILABLE** |
| Confusion Matrix | N/A | `Final_drone.pt` / `video_mobilenet.h5` | — | — | **NOT AVAILABLE** |
| Tracking Metrics (MOTA, IDF1, HOTA) | N/A | `airshield_app.py` (YOLO11n + BoT-SORT) | — | — | **NOT AVAILABLE** |

### Audio Metrics

| Metric | Value | Model/component | Dataset/split | Source file | Verification status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Accuracy (Acoustic Model) | 86% | Unspecified Acoustic Model | "representative test set" (unspecified) | `fusion_accuracy_plot.py`, `report.pdf` (Fig 2) | **REPORTED IN EXISTING DOCUMENT** (hardcoded in `fusion_accuracy_plot.py`; **NOT INDEPENDENTLY VERIFIED**) |
| Accuracy | N/A | `audio_model.pkl` (RF, 200 trees) | `data/audio` (80/20 split of 90 files) | `train_audio_model.py` | **NOT AVAILABLE** (printed to stdout during past run, not saved) |
| Accuracy | N/A | `audio_drone_detector.pkl` (RF, 100 trees) | External dataset (`audio_metadata_shuffled.csv`) | `train_audio.py` | **NOT AVAILABLE** |
| Precision | N/A | `audio_model.pkl` / `audio_drone_detector.pkl` | — | — | **NOT AVAILABLE** |
| Recall | N/A | `audio_model.pkl` / `audio_drone_detector.pkl` | — | — | **NOT AVAILABLE** |
| F1-score | N/A | `audio_model.pkl` / `audio_drone_detector.pkl` | — | — | **NOT AVAILABLE** |
| ROC-AUC | N/A | `audio_model.pkl` / `audio_drone_detector.pkl` | — | — | **NOT AVAILABLE** |
| Confusion Matrix | N/A | `audio_model.pkl` / `audio_drone_detector.pkl` | — | — | **NOT AVAILABLE** |

### Multimodal Fusion & System Metrics

| Metric | Value | Model/component | Dataset/split | Source file | Verification status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Overall Accuracy (Fusion Model) | 94% | Multimodal Fusion (`fuse_audio_video`) | "representative test set" (unspecified) | `fusion_accuracy_plot.py`, `report.pdf` (Sec V, Fig 2) | **REPORTED IN EXISTING DOCUMENT** (hardcoded in `fusion_accuracy_plot.py`; **NOT INDEPENDENTLY VERIFIED**) |
| False-Positive Rate | N/A | `fusion_engine.py` | — | — | **NOT AVAILABLE** |
| False-Negative Rate | N/A | `fusion_engine.py` | — | — | **NOT AVAILABLE** |
| Detection Latency / FPS | N/A | `app.py` / `airshield_app.py` | — | — | **NOT AVAILABLE** |
| Sample UI Screenshot Output | Threat Score: 97/100 (CRITICAL), Audio: `drone` (90.0%), Video: `drone` (312 frames) | `app.py` (`/detect/fusion`) | `V_DRONE_087.mp4` + `DRONE_*.wav` (single demo run) | `2.jpg`, `report.pdf` (Fig 1) | **VERIFIED FROM EXISTING EVALUATION OUTPUT** (single qualitative demo screenshot; note Video confidence bar shows hardcoded fallback `80%` from `static/app.js` line 145) |
| Sample Audio UI Output | `helicopter` (89.00%) | `utils/audio_infer.py` | `HELICOPTER_002.wav` | `report.pdf` (Fig 3) | **VERIFIED FROM EXISTING EVALUATION OUTPUT** (single qualitative demo screenshot) |
| Sample Video UI Output | `drone` (HIGH, 301 frames) | `utils/video_infer.py` | `V_DRONE_002.mp4` | `report.pdf` (Fig 4) | **VERIFIED FROM EXISTING EVALUATION OUTPUT** (single qualitative demo screenshot) |
