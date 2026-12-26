from utils.threat_scorer import compute_threat_score
from utils.behavior_analyzer import analyze_behavior
from utils.alert_engine import generate_alert


def fuse_audio_video(audio_result, video_result):
    # ===============================
    # FUSION DECISION LOGIC
    # ===============================
    if audio_result["class"] == video_result["final_class"] == "drone":
        fusion_decision = "CONFIRMED DRONE THREAT"
        confidence_level = "VERY HIGH"

    elif audio_result["confidence"] < 0.6 and video_result["final_class"] == "drone":
        fusion_decision = "POSSIBLE STEALTH DRONE"
        confidence_level = "MEDIUM"

    else:
        fusion_decision = "INCONCLUSIVE"
        confidence_level = "UNKNOWN"

    fusion_result = {
        "fusion_decision": fusion_decision,
        "confidence_level": confidence_level,
        "audio_class": audio_result["class"],
        "video_class": video_result["final_class"],
        "audio_confidence": audio_result["confidence"]
    }

    # ===============================
    # THREAT SCORING
    # ===============================
    threat_result = compute_threat_score(
        audio_result,
        video_result,
        fusion_result
    )

    # ===============================
    # BEHAVIOR ANALYSIS (SAFE, RULE-BASED)
    # ===============================
    behavior_result = analyze_behavior(
        video_result,
        audio_result
    )

    # ===============================
    # ADAPTIVE ALERT GENERATION (SAFE)
    # ===============================
    alert_result = generate_alert(
        threat_result["threat_level"]
    )

    # ===============================
    # FINAL MERGED OUTPUT
    # ===============================
    return {
        "audio": audio_result,
        "video": video_result,
        "fusion": fusion_result,
        "threat": threat_result,
        "behavior": behavior_result,
        "alert": alert_result   # ✅ ADDED CORRECTLY
    }
