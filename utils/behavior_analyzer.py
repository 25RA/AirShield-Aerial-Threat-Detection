def analyze_behavior(video_result, audio_result):
    behaviors = []
    anomaly_score = 0

    frames = video_result["total_frames"]
    video_class = video_result["final_class"]
    audio_class = audio_result["class"]
    audio_conf = audio_result["confidence"]

    # --- Flight behavior inference (SAFE RULE-BASED) ---

    # Airplane behavior
    if video_class == "airplane" and frames > 200:
        behaviors.append("Straight-line transit pattern (airplane-like)")
        anomaly_score += 5  # Low concern

    # Drone hovering / loitering
    if video_class == "drone" and frames > 250:
        behaviors.append("Hovering or loitering behavior detected")
        anomaly_score += 30

    # Surveillance behavior
    if video_class == "drone" and frames > 300:
        behaviors.append("Persistent aerial presence suggests surveillance activity")
        anomaly_score += 20

    # Stealth drone logic
    if video_class == "drone" and audio_conf < 0.6:
        behaviors.append("Weak acoustic signature suggests stealth drone")
        anomaly_score += 25

    # Cap score
    anomaly_score = min(anomaly_score, 100)

    # Severity mapping
    if anomaly_score >= 70:
        anomaly_level = "SEVERE"
    elif anomaly_score >= 40:
        anomaly_level = "MODERATE"
    elif anomaly_score > 0:
        anomaly_level = "LOW"
    else:
        anomaly_level = "NONE"

    return {
        "anomaly_score": anomaly_score,
        "anomaly_level": anomaly_level,
        "behaviors": behaviors
    }
