def generate_alert(threat_level):
    if threat_level == "SAFE":
        return {
            "alert_text": "No immediate threat detected.",
            "alert_level": "SAFE",
            "alert_color": "green"
        }

    if threat_level == "MEDIUM":
        return {
            "alert_text": "Potential aerial activity detected. Monitoring.",
            "alert_level": "MEDIUM",
            "alert_color": "yellow"
        }

    if threat_level == "HIGH":
        return {
            "alert_text": "ALERT: High-risk aerial object detected!",
            "alert_level": "HIGH",
            "alert_color": "orange"
        }

    if threat_level == "CRITICAL":
        return {
            "alert_text": "🚨 CRITICAL ALERT: Confirmed hostile aerial threat!",
            "alert_level": "CRITICAL",
            "alert_color": "red"
        }

    return {
        "alert_text": "Unknown threat state.",
        "alert_level": "UNKNOWN",
        "alert_color": "gray"
    }
