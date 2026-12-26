# AirShield — Implementation, Reproducibility & Improvement Checklist

This document summarizes the Phase 3 implementation and reproducibility audit alongside prioritized engineering and research improvements.

---

## 1. Critical Issues & Reproducibility Audit

| # | Category | Issue & Location | Impact | Recommended Fix |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Logic / API Bug** | **Fusion endpoint ignores video-only requests** (`app.py`, lines 52–63): `if video_file:` and `fuse_audio_video(...)` are nested inside `if audio_file:`. | Sending only a video file (or missing audio) causes `detect_fusion()` to return `None`, raising a Flask `TypeError` (500 error). | Unnest `if video_file:` and `fuse_audio_video(...)` so both modalities are handled independently before fusion. |
| 2 | **Frontend / Explainability Bug** | **Hardcoded 80% video confidence fallback** (`static/app.js`, line 145): `const videoConf = Math.round((data.video.confidence \|\| 0.8) * 100);`. `utils/video_infer.py` never returns a `confidence` key. | The UI always displays **Video Confidence: 80%** regardless of actual model confidence or even when `final_class` is `"unknown"`. | Compute and return `vote_ratio` or mean top-class probability in `utils/video_infer.py`, and remove the `0.8` fallback in `app.js`. |
| 3 | **Logic Bug** | **Unhandled `LOW` threat level in alert engine** (`utils/alert_engine.py`): `threat_scorer.py` returns `"LOW"` for scores 30–49, but `alert_engine.py` only checks `SAFE`, `MEDIUM`, `HIGH`, `CRITICAL`. | Scores in [30, 49] fall through to `"Unknown threat state."` (`UNKNOWN`, `gray`). | Add an explicit `if threat_level == "LOW":` branch in `generate_alert()`. |
| 4 | **Fusion Logic Gap** | **Unreachable / incomplete fusion branches** (`utils/fusion_engine.py`): Only checks `(drone, drone)` and `(audio_conf < 0.6, drone)`. | If `audio == "drone"` (high conf) and `video != "drone"` (e.g., occlusion/night), or `video == "helicopter"`, fusion returns `INCONCLUSIVE` (`UNKNOWN`) — contradicting Table 3 of `report.pdf`. | Implement full rule matrix covering audio-only drone, helicopter threats, bird/airplane safe confirmations, and disagreement states. |
| 5 | **Preprocessing Mismatch** | **BGR vs. RGB channel order in MobileNetV2** (`train_video_mobilenet.py` line 32–37, `utils/video_infer.py` line 41–42): `cv2.imread`/`VideoCapture` yields BGR, passed directly to `mobilenet_v2.preprocess_input()` without `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`. | MobileNetV2 ImageNet weights expect RGB; BGR input degrades transfer-learning feature quality (though consistent between train and infer). | Convert BGR→RGB before `preprocess_input()` and retrain `video_mobilenet.h5`. |
| 6 | **Missing Dependencies** | **`requirements.txt` is incomplete**: Missing `streamlit`, `joblib`, `pandas`, `h5py` (and no pinned versions). | Fresh environment setup from `requirements.txt` fails to run `airshield_app.py` (`streamlit`, `joblib`, `pandas`) or `utils/*.py` (`joblib`). | Add `streamlit`, `joblib`, `pandas` and pin tested package versions in `requirements.txt`. |
| 7 | **Version Mismatch** | **scikit-learn pickle version warning**: `.pkl` models were saved with `scikit-learn 1.7.1`, current environment has `1.7.2` (`InconsistentVersionWarning`). | Potential unpickling breakage across environments. | Pin `scikit-learn` or export models via ONNX / retrain in pinned environment. |
| 8 | **Missing Dataset / Training Reproducibility** | **`train_audio.py` cannot run**: References `data/audio/audio_metadata_shuffled.csv` and up to 2,000 WAVs, which are not in `data/audio/` (only 90 WAVs in 3 folders). | `audio_drone_detector.pkl` cannot be reproduced from repository contents. | Document external dataset source or remove legacy `train_audio.py` in favor of `train_audio_model.py`. |
| 9 | **Data Leakage Risk** | **Frame-level random split in `train_video_mobilenet.py`** (line 55): `train_test_split` splits individual frames (`video_frames/`) randomly rather than by source video ID. | Adjacent frames from the same video (`V_DRONE_001.mp4_0.jpg`, `_1.jpg`) appear in both train and validation sets, inflating validation accuracy. | Group-split by source video filename (`GroupShuffleSplit`) so no video spans train and validation. |
| 10 | **Path & Temp File Issues** | **Relative paths & uncleaned uploads**: `utils/video_infer.py` uses relative `"models/..."` (breaks if CWD != repo root); `app.py` saves uploads to `uploads/` without sanitization (`werkzeug.utils.secure_filename`) or cleanup; `airshield_app.py` uses hardcoded `"temp_video.mp4"` (race condition). | Path errors on non-root launch, disk bloat, path traversal risk, and concurrent user collisions in Streamlit. | Use `BASE_DIR` (as in `utils/audio_infer.py`), `tempfile.NamedTemporaryFile`, and `secure_filename`. |
| 11 | **Broken / Orphaned Assets** | **`templates/intro.html`** references `/static/airshield_logo.png` (actual file is `/static/images/airshield_logo.png`) and has no Flask route. **`utils/flight_path.py`** is never imported. | Dead code and broken asset link if `intro.html` is ever served. | Remove or wire `intro.html` properly; integrate `flight_path.py` or remove dead module. |
| 12 | **Documentation / Code Drift** | **`report.pdf` & `fusion_accuracy_plot.py` vs. Code**: `report.pdf` claims "deep learning" audio classifier, "object detection" in the fusion pipeline, and 86%/89%/94% accuracy from `fusion_accuracy_plot.py` (which are hardcoded). `airshield_app.py` comments say YOLOv8 + ByteTrack, while `Final_drone.pt` is YOLO11n + BoT-SORT. | Severe credibility risk during technical review (e.g., IISc VISTA Lab interview). | Align all documentation, papers, and claims strictly with verified code and run genuine held-out evaluations. |

---

## 2. Prioritized Research & Engineering Improvement Checklist

### Immediate Fixes (1–2 Days)
- [ ] Fix `app.py` `/detect/fusion` indentation bug so video-only and audio-only fallbacks work.
- [ ] Fix `utils/alert_engine.py` to handle `threat_level == "LOW"`.
- [ ] Return actual visual confidence (`vote_ratio` / mean probability) from `utils/video_infer.py` and remove the `0.8` fallback in `static/app.js`.
- [ ] Update `requirements.txt` with `streamlit`, `joblib`, `pandas`, and pinned versions.
- [ ] Replace `temp_video.mp4` in `airshield_app.py` with `tempfile.NamedTemporaryFile`.

### Evaluation & Scientific Rigor (1 Week)
- [ ] Implement a proper **evaluation script** (`evaluate.py`) computing Precision, Recall, F1, Confusion Matrix, and ROC-AUC on held-out test splits.
- [ ] Fix **video-level group splitting** (`GroupShuffleSplit` by video ID) in `train_video_mobilenet.py` to eliminate frame-level data leakage.
- [ ] Run `Final_drone.pt` (YOLO11n) validation on a labeled drone detection test set to obtain real `mAP@0.5`, `mAP@0.5:0.95`, Precision, Recall, and FPS/latency benchmarks.
- [ ] Replace hardcoded `fusion_accuracy_plot.py` with plots generated from actual test-set predictions.

### Architectural Upgrades (2–4 Weeks — Research Track)
- [ ] **Unify the two stacks**: Integrate YOLO11n detection + BoT-SORT tracking into the Flask multimodal pipeline (replacing or complementing full-frame MobileNetV2 classification, which struggles on small distant drones).
- [ ] **True Spatio-Temporal Behavior Analysis**: Replace frame-count heuristics in `utils/behavior_analyzer.py` with trajectory-based features from BoT-SORT tracklets (velocity, loitering radius, dwell time, heading entropy).
- [ ] **Learned / Calibrated Multimodal Fusion**: Train a calibrated late-fusion meta-classifier (e.g., Logistic Regression / temperature-scaled confidence fusion) on paired audio-video features instead of fixed thresholds.
- [ ] **Domain Adaptation for Complex Environments**: Evaluate robustness under low-light, occlusion, and cluttered urban/traffic backgrounds.
