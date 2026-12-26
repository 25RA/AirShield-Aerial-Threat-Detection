# AirShield — Final Documentation Consistency Review

This document records the final 10-point consistency review across all files in `research_audit/` and lists all corrections applied as well as remaining uncertainties.

---

## 1. Ten-Point Consistency Checklist & Corrections Applied

| # | Check Item | Finding Before Review | Action Taken | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Replace all absolute `file:///` links with valid relative GitHub links** | `README.draft.md` and `technical_audit.md` contained local `file:///c:/Users/rajaw/...` links. | Replaced with relative GitHub paths (`research_audit/architecture.md` in `README.draft.md`; `metrics_inventory.md` and `improvement_checklist.md` in `technical_audit.md`). | **Resolved** |
| 2 | **Remove any outdated academic semester information** | `README.draft.md` Section 20 referenced `"5th Semester Minor Project"`. | Removed semester reference; updated to `"Project authored by Aanchal Rajawat (IIIT Naya Raipur)."` | **Resolved** |
| 3 | **Ensure hardcoded 86%, 89%, 94% accuracy chart is never presented as an empirical result** | Verified across all 5 files: `fusion_accuracy_plot.py` is explicitly flagged as hardcoded/illustrative and `NOT INDEPENDENTLY VERIFIED`. | No change needed; verified consistent across all documents. | **Verified** |
| 4 | **Ensure YOLO11n and MobileNetV2 are described as separate visual pipelines** | Verified in `architecture.md`, `technical_audit.md`, `metrics_inventory.md`, and `README.draft.md`: MobileNetV2 (`app.py`) and YOLO11n (`airshield_app.py`) are explicitly documented as separate, unintegrated pipelines. | No change needed. | **Verified** |
| 5 | **Describe BoT-SORT accurately without overstating tracking evaluation** | Verified: BoT-SORT (`botsort.yaml`) is noted as Ultralytics' default tracker in `airshield_app.py`, `boxes.id` is not used for trajectory association (only `boxes.xyxy[0]`), and tracking metrics (MOTA, IDF1, HOTA) are marked `NOT AVAILABLE`. | No change needed. | **Verified** |
| 6 | **Clarify that the YOLO training dataset path is external and provenance is not fully established** | `metrics_inventory.md` listed `/content/Drones-4/data.yaml`, but `technical_audit.md` and `README.draft.md` did not explicitly state its external/unverified provenance. | Added explicit external-dataset provenance notes in `README.draft.md` (Sec. 10), `technical_audit.md` (Sec. 9), and `metrics_inventory.md` (Sec. 1A). | **Resolved** |
| 7 | **Check every dataset count against actual inventory** | `data/audio/` (90: 30/30/30), `data/videos/` (570: 118/102/228/122), `video_frames/` (8,805: 1,832/1,587/3,506/1,880), `runs/detect/predict_web/` (1) were exact; `uploads/` was listed as `54` instead of `52`. | Corrected `uploads/` count from `54` to `52` in `technical_audit.md`. | **Resolved** |
| 8 | **Ensure no unverified model metrics are presented as experimental results** | All unverified metrics are marked `NOT AVAILABLE` or `NOT INDEPENDENTLY VERIFIED` in `metrics_inventory.md`; only qualitative demo screenshots (`1.jpg`, `2.jpg`, `report.pdf` Figs 1, 3, 4) are marked `VERIFIED FROM EXISTING EVALUATION OUTPUT`. | No change needed. | **Verified** |
| 9 | **Make README screenshots use repository-relative paths** | `README.draft.md` Section 16 used `file:///` links for `1.jpg` and `2.jpg`. | Updated to repository-relative Markdown image embeds `![...](1.jpg)` and `![...](2.jpg)` (assuming `README.draft.md` is placed at repo root as `README.md`). | **Resolved** |
| 10 | **Check installation and launch instructions against actual project** | `requirements.txt` omits `streamlit`, `joblib`, and `pandas`, which are required by `airshield_app.py` and `utils/*.py`. `README.draft.md` accurately instructs installing both `requirements.txt` and those three packages, and documents both `streamlit run airshield_app.py` and `python app.py`. | No change needed. | **Verified** |

---

## 2. Remaining Uncertainties

1. **External Training Data Provenance**:
   - `models/Final_drone.pt` references `/content/Drones-4/data.yaml` and `/content/drive/MyDrive/Drone/yolo11n.pt`. The exact source, license, class balance, and train/val/test split of `Drones-4` cannot be verified from this repository.
   - `train_audio.py` references `data/audio/audio_metadata_shuffled.csv` (absent locally), so the exact dataset used to train `models/audio_drone_detector.pkl` is unverified.
2. **Unverified Runtime Execution**:
   - Neither `app.py` nor `airshield_app.py` was executed live during this audit (per audit constraints). Runtime behavior, end-to-end latency, and `.mp3` decoding (which depends on system `ffmpeg`/`audioread`) remain unverified at execution time.
3. **Unverified Model Generalization**:
   - Because `train_video_mobilenet.py` uses a frame-level random split on `video_frames/`, and no held-out evaluation scripts or logs exist for `Final_drone.pt`, `video_mobilenet.h5`, `audio_model.pkl`, or `audio_drone_detector.pkl`, true generalization performance (mAP, F1, ROC-AUC, FPR/FNR) on unseen videos/audio is unknown.
4. **Hardcoded vs. Empirical Origin of `86% / 89% / 94%`**:
   - Whether `86%`, `89%`, and `94%` in `fusion_accuracy_plot.py` were rough estimates from manual spot checks or purely illustrative placeholders cannot be determined from the repository alone.
