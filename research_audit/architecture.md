# AirShield System Architecture

This document presents five Mermaid architecture diagrams derived strictly from verified source code and model artifacts in the AirShield repository. Components that are partially implemented, disconnected between the two parallel entry points, or unverified at runtime are explicitly marked.

---

## 1. High-Level System Architecture

AirShield currently exists as **two separate, unintegrated application stacks** sharing the same repository:
1. **Flask Multimodal Command Center (`app.py`)**: Uses MobileNetV2 (4-class frame classification) + Random Forest (3-class audio classification) + rule-based fusion, threat scoring, behavior analysis, and alert generation.
2. **Streamlit Prototype (`airshield_app.py`)**: Uses YOLO11n (`Final_drone.pt`, 1-class drone detection + tracking) + a separate binary Random Forest (`audio_drone_detector.pkl`) + 2D pixel-coordinate flight path plotting, with **no multimodal fusion**.

```mermaid
flowchart TB
    subgraph Inputs["Input Media"]
        A_IN["Audio Upload (.wav / .mp3)"]
        V_IN["Video Upload (.mp4 / .avi / .mov)"]
    end

    subgraph FlaskStack["Stack A: Flask Multimodal System (app.py)"]
        direction TB
        F_UI["Web UI (templates/index.html + static/app.js)"]
        F_API["Flask REST API (app.py)"]
        F_AUD["Audio Inference (utils/audio_infer.py)\nRF 200 trees, 3 classes"]
        F_VID["Video Inference (utils/video_infer.py)\nMobileNetV2, 4 classes"]
        F_FUS["Rule-Based Fusion Engine (utils/fusion_engine.py)"]
        F_THR["Threat Scorer (utils/threat_scorer.py)"]
        F_BEH["Behavior Analyzer (utils/behavior_analyzer.py)"]
        F_ALT["Alert Engine (utils/alert_engine.py)"]

        F_UI -->|"HTTP POST (Audio / Video)"| F_API
        F_API --> F_AUD
        F_API --> F_VID
        F_AUD --> F_FUS
        F_VID --> F_FUS
        F_FUS --> F_THR
        F_FUS --> F_BEH
        F_THR --> F_ALT
        F_ALT -->|"Alert & Threat JSON"| F_API
        F_BEH -->|"Behavior JSON"| F_API
        F_API -->|"Threat Assessment & Alert Response"| F_UI
    end

    subgraph StreamlitStack["Stack B: Streamlit Prototype (airshield_app.py)"]
        direction TB
        S_UI["Streamlit Dashboard (airshield_app.py)"]
        S_AUD["Inline Audio Classifier\nRF 100 trees, 2 classes"]
        S_VID["Inline Video Detector & Tracker\nYOLO11n (Final_drone.pt), 1 class"]
        S_TRAJ["2D Pixel Trajectory Plot\n(Matplotlib)"]

        S_UI --> S_AUD
        S_UI --> S_VID
        S_VID --> S_TRAJ
    end

    subgraph UnusedOrPartial["Disconnected / Standalone Modules"]
        FP["utils/flight_path.py (Unused by app.py)"]
        Y8["yolov8n.pt (Unused COCO weights)"]
        PLOT["fusion_accuracy_plot.py (Hardcoded chart script)"]
    end

    A_IN --> F_UI
    V_IN --> F_UI
    A_IN --> S_UI
    V_IN --> S_UI
```

---

## 2. Video Detection and Tracking Pipeline

The repository implements **two distinct visual pipelines**:
- **Pipeline 2A (`utils/video_infer.py`)**: Frame-level **image classification** (not object detection or tracking) using MobileNetV2, followed by majority-vote temporal aggregation.
- **Pipeline 2B (`airshield_app.py`)**: Frame-by-frame **object detection and multi-object tracking** using YOLO11n (`models/Final_drone.pt`), capped at 300 frames, with 2D pixel-center trajectory plotting.

```mermaid
flowchart LR
    subgraph P2A["Pipeline 2A: MobileNetV2 Frame Classification (utils/video_infer.py)"]
        direction TB
        V1["Input Video (.mp4 / .avi)"] --> CAP1["cv2.VideoCapture\n(All frames)"]
        CAP1 --> PRE1["Resize 224x224\nMobileNetV2 preprocess_input\n(Note: BGR input, no BGR->RGB)"]
        PRE1 --> MNV2["MobileNetV2 Classifier\n(models/video_mobilenet.h5)\n4 classes: airplane, bird, drone, helicopter"]
        MNV2 --> THR1{"Frame conf >= 0.60?"}
        THR1 -->|"Yes"| VOTE["Collect frame vote\n(video_label_encoder.pkl)"]
        THR1 -->|"No"| SKIP1["Discard frame"]
        VOTE --> AGG["Counter majority vote\ntop_count / len(votes) >= 0.65"]
        AGG -->|"Pass"| CLS1["final_class"]
        AGG -->|"Fail / Empty"| UNK1["final_class = unknown"]
        CLS1 --> TMAP["Static threat_map\ndrone/helicopter->HIGH\nairplane/bird->SAFE"]
    end

    subgraph P2B["Pipeline 2B: YOLO11n Detection & Tracking (airshield_app.py)"]
        direction TB
        V2["Input Video (.mp4 / .avi / .mov)"] --> CAP2["cv2.VideoCapture\n(max_frames = 300)"]
        CAP2 --> YOLO["YOLO11n model.track()\n(models/Final_drone.pt)\npersist=True, conf=0.5\nDefault tracker: BoT-SORT"]
        YOLO --> ANN["results[0].plot()\nRender to Streamlit"]
        YOLO --> BOX{"Boxes detected?"}
        BOX -->|"Yes"| CTR["Extract boxes.xyxy[0]\nCompute (x_center, y_center)\nin pixel coordinates"]
        CTR --> TRAJ["Append to trajectory_data\nPlot 2D Matplotlib trajectory"]
    end
```

---

## 3. Audio Classification Pipeline

There are **two separate Random Forest audio classifiers** with different label spaces and preprocessing details:
- **Pipeline 3A (`utils/audio_infer.py`)**: 3-class classifier (`background`, `drone`, `helicopter`) trained by `train_audio_model.py` (200 trees, full audio duration).
- **Pipeline 3B (`airshield_app.py`)**: Binary classifier (`0`: Normal, `1`: Drone) trained by `train_audio.py` (100 trees, 3-second duration; metadata CSV missing locally).

```mermaid
flowchart LR
    subgraph P3A["Pipeline 3A: Flask 3-Class Audio Classifier (utils/audio_infer.py)"]
        direction TB
        A1["Audio File (.wav / .mp3*)"] --> LIB1["librosa.load(sr=22050)\nFull duration"]
        LIB1 --> MFCC1["librosa.feature.mfcc(n_mfcc=40)\nMean across time axis -> (1, 40)"]
        MFCC1 --> RF1["RandomForestClassifier\n(models/audio_model.pkl, 200 trees)"]
        RF1 --> PROB1["predict_proba() -> max prob"]
        PROB1 --> TH1{"prob >= 0.60?"}
        TH1 -->|"Yes"| LE1["label_encoder.inverse_transform()\n(background / drone / helicopter)"]
        TH1 -->|"No"| UNK_A["class = unknown"]
    end

    subgraph P3B["Pipeline 3B: Streamlit Binary Audio Classifier (airshield_app.py)"]
        direction TB
        A2["Audio File (.wav)"] --> LIB2["librosa.load(sr=22050, duration=3)"]
        LIB2 --> MFCC2["librosa.feature.mfcc(n_mfcc=40)\nMean across time axis -> (1, 40)"]
        MFCC2 --> RF2["RandomForestClassifier\n(models/audio_drone_detector.pkl, 100 trees)"]
        RF2 --> PRED2["predict() -> 0 or 1\n(No confidence threshold)"]
        PRED2 --> MAP2["1 -> Drone Detected\n0 -> Normal (Non-Drone)"]
    end
```
*\*Note: `.mp3` decoding depends on system `ffmpeg`/`audioread` availability.*

---

## 4. Multimodal Fusion and Threat Assessment Pipeline

Implemented exclusively in `utils/fusion_engine.py`, `utils/threat_scorer.py`, `utils/behavior_analyzer.py`, and `utils/alert_engine.py` (used by `app.py` `/detect/fusion`). All logic is **deterministic and rule-based**.

```mermaid
flowchart TD
    AUD["Audio Output\n{class, confidence}"] --> FUS
    VID["Video Output\n{final_class, threat_level, total_frames}"] --> FUS

    subgraph FUS["Rule-Based Fusion Engine (utils/fusion_engine.py)"]
        direction TB
        R1{"audio.class == 'drone'\nAND video.final_class == 'drone'?"}
        R1 -->|"Yes"| D1["CONFIRMED DRONE THREAT\nconfidence_level: VERY HIGH"]
        R1 -->|"No"| R2{"audio.confidence < 0.6\nAND video.final_class == 'drone'?"}
        R2 -->|"Yes"| D2["POSSIBLE STEALTH DRONE\nconfidence_level: MEDIUM"]
        R2 -->|"No"| D3["INCONCLUSIVE\nconfidence_level: UNKNOWN"]
    end

    FUS --> TS
    FUS --> BA

    subgraph TS["Threat Scorer (utils/threat_scorer.py)"]
        direction TB
        S1["Audio: +int(conf*30) if drone/helicopter (max 30)"]
        S2["Video: +40 if drone, +20 if airplane (max 40)"]
        S3["Fusion: +20 if CONFIRMED DRONE THREAT (max 20)"]
        S4["Duration: +10 if total_frames > 200 (max 10)"]
        S5["Sum capped at 100 -> Threat Level\n>=85 CRITICAL | >=70 HIGH | >=50 MEDIUM\n>=30 LOW | <30 SAFE"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    subgraph BA["Behavior Analyzer (utils/behavior_analyzer.py)"]
        direction TB
        B1["airplane & frames > 200 -> +5 anomaly"]
        B2["drone & frames > 250 -> +30 anomaly (loitering)"]
        B3["drone & frames > 300 -> +20 anomaly (surveillance)"]
        B4["drone & audio_conf < 0.6 -> +25 anomaly (stealth)"]
        B5["Sum capped at 100 -> Anomaly Level\n>=70 SEVERE | >=40 MODERATE | >0 LOW | 0 NONE"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    TS -->|"threat_level"| ALT["Alert Engine (utils/alert_engine.py)\n(Note: LOW maps to UNKNOWN fallback)"]
    BA --> OUT["Merged JSON Response"]
    ALT --> OUT
```

---

## 5. Application Architecture (Frontend, Backend, Inference, Models)

```mermaid
flowchart LR
    subgraph Frontend["Frontend Layer"]
        HTML["templates/index.html\n(Landing + Command Center UI)"]
        JS["static/app.js\n(Fetch calls, DOM updates, bars)"]
        CSS["static/style.css"]
        INTRO["templates/intro.html (Orphaned/Unused)"]
    end

    subgraph Backend["Backend Layer (Flask: app.py)"]
        R_HOME["GET /"]
        R_AUD["POST /detect/audio"]
        R_VID["POST /detect/video"]
        R_FUS["POST /detect/fusion\n(Bug: video ignored if audio missing)"]
        UPL["uploads/ (Persistent temp storage)"]
    end

    subgraph Inference["Inference & Logic Layer (utils/)"]
        IA["utils/audio_infer.py"]
        IV["utils/video_infer.py"]
        IF["utils/fusion_engine.py"]
        IT["utils/threat_scorer.py"]
        IB["utils/behavior_analyzer.py"]
        IAL["utils/alert_engine.py"]
    end

    subgraph Models["Model Artifacts (models/)"]
        M_AM["audio_model.pkl (RF, 200 trees)"]
        M_LE["label_encoder.pkl (3 classes)"]
        M_VM["video_mobilenet.h5 (MobileNetV2)"]
        M_VLE["video_label_encoder.pkl (4 classes)"]
    end

    HTML --> JS
    JS --> R_AUD
    JS --> R_VID
    JS --> R_FUS
    R_HOME --> HTML
    R_AUD --> UPL --> IA
    R_VID --> UPL --> IV
    R_FUS --> UPL
    R_FUS --> IA
    R_FUS --> IV
    R_FUS --> IF
    IF --> IT
    IF --> IB
    IF --> IAL
    IA --> M_AM
    IA --> M_LE
    IV --> M_VM
    IV --> M_VLE
```
