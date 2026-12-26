def compute_threat_score(audio_result, video_result, fusion_result):
    score = 0
    reasons = []

    # ---- Audio contribution (max 30) ----
    if audio_result["class"] in ["drone", "helicopter"]:
        audio_score = int(audio_result["confidence"] * 30)
        score += audio_score
        reasons.append(f"Audio detected {audio_result['class']}")

    # ---- Video contribution (max 40) ----
    if video_result["final_class"] == "drone":
        score += 40
        reasons.append("Video confirms drone presence")
    elif video_result["final_class"] == "airplane":
        score += 20
        reasons.append("Video shows airplane")

    # ---- Fusion agreement bonus (max 20) ----
    if fusion_result["fusion_decision"] == "CONFIRMED DRONE THREAT":
        score += 20
        reasons.append("Audio & video agree")

    # ---- Duration consistency (max 10) ----
    if video_result["total_frames"] > 200:
        score += 10
        reasons.append("Sustained visual tracking")

    # Cap score
    score = min(score, 100)

    # ---- Threat level mapping ----
    if score >= 85:
        level = "CRITICAL"
    elif score >= 70:
        level = "HIGH"
    elif score >= 50:
        level = "MEDIUM"
    elif score >= 30:
        level = "LOW"
    else:
        level = "SAFE"

    return {
        "threat_score": score,
        "threat_level": level,
        "reasoning": reasons
    }
