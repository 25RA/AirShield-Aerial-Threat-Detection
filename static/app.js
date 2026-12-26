// ===============================
// AIRSHIELD FRONTEND CONTROLLER
// ===============================


// ---------- AUDIO ----------
function sendAudio() {
    const fileInput = document.getElementById("audioFile");
    const resultBox = document.getElementById("audioResult");

    if (!fileInput.files.length) {
        alert("Please select an audio file");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    resultBox.innerHTML = "🔄 Analyzing audio...";

    fetch("/detect/audio", { method: "POST", body: formData })
        .then(res => res.json())
        .then(data => {
            resultBox.innerHTML = `
                <div class="fusion-card">
                    <h3>Audio Intelligence Result</h3>
                    <p><b>Detected Class:</b> ${data.class}</p>
                    <p><b>Confidence:</b> ${(data.confidence * 100).toFixed(2)}%</p>
                </div>
            `;
        })
        .catch(() => resultBox.innerHTML = "❌ Audio analysis failed");
}


// ---------- VIDEO ----------
function sendVideo() {
    const fileInput = document.getElementById("videoFile");
    const resultBox = document.getElementById("videoResult");

    if (!fileInput.files.length) {
        alert("Please select a video file");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    resultBox.innerHTML = "🔄 Analyzing video...";

    fetch("/detect/video", { method: "POST", body: formData })
        .then(res => res.json())
        .then(data => {
            resultBox.innerHTML = `
                <div class="fusion-card">
                    <h3>Visual Surveillance Result</h3>
                    <p><b>Classification:</b> ${data.final_class}</p>
                    <p><b>Threat Level:</b> ${data.threat_level}</p>
                    <p><b>Total Frames:</b> ${data.total_frames}</p>
                </div>
            `;
        })
        .catch(() => resultBox.innerHTML = "❌ Video analysis failed");
}


// ---------- FUSION ----------
function sendFusion() {
    const audioFile = document.getElementById("fusionAudio").files[0];
    const videoFile = document.getElementById("fusionVideo").files[0];
    const resultBox = document.getElementById("fusionResult");

    if (!audioFile || !videoFile) {
        alert("Select both audio and video files");
        return;
    }

    document.getElementById("fusionAudioPlayer").src = URL.createObjectURL(audioFile);
    document.getElementById("fusionVideoPlayer").src = URL.createObjectURL(videoFile);

    const formData = new FormData();
    formData.append("audio", audioFile);
    formData.append("video", videoFile);

    resultBox.innerHTML = "🔄 Running multimodal fusion...";

    fetch("/detect/fusion", { method: "POST", body: formData })
        .then(res => res.json())
        .then(data => {

            resultBox.innerHTML = `
                <div class="alert-box">
                    🚨 SYSTEM ALERT: ${data.alert.alert_text}
                </div>

                <div class="fusion-card">
                    <h3>Fusion Summary</h3>
                    <p><b>Decision:</b> ${data.fusion.fusion_decision}</p>
                    <p><b>Confidence:</b> ${data.fusion.confidence_level}</p>
                    <p><b>Threat Score:</b> ${data.threat.threat_score} / 100</p>
                    <p><b>Threat Level:</b> ${data.threat.threat_level}</p>
                </div>

                <div class="fusion-card">
                    <h3>Flight Behavior Analysis</h3>
                    <ul>${data.behavior.behaviors.map(b => `<li>${b}</li>`).join("")}</ul>
                    <p><b>Anomaly Level:</b> ${data.behavior.anomaly_level}</p>
                </div>

                <div class="fusion-card">
                    <h3>Decision Reasoning</h3>
                    <ul>${data.threat.reasoning.map(r => `<li>${r}</li>`).join("")}</ul>
                </div>

                <div class="fusion-card">
                    <h3>Threat Score</h3>
                    <div class="bar-bg">
                        <div id="threatScoreBar" class="bar danger"></div>
                    </div>
                    <span id="threatScoreText"></span>/100
                </div>

                <div class="fusion-card">
                    <h3>Audio vs Video Confidence</h3>

                    <p>Audio</p>
                    <div class="bar-bg">
                        <div id="audioConfBar" class="bar safe"></div>
                    </div>
                    <span id="audioConfText"></span>

                    <p>Video</p>
                    <div class="bar-bg">
                        <div id="videoConfBar" class="bar warning"></div>
                    </div>
                    <span id="videoConfText"></span>
                </div>
            `;

            const score = data.threat.threat_score;
            document.getElementById("threatScoreBar").style.width = score + "%";
            document.getElementById("threatScoreText").innerText = score;

            const audioConf = Math.round(data.audio.confidence * 100);
            const videoConf = Math.round((data.video.confidence || 0.8) * 100);

            document.getElementById("audioConfBar").style.width = audioConf + "%";
            document.getElementById("videoConfBar").style.width = videoConf + "%";

            document.getElementById("audioConfText").innerText = audioConf + "%";
            document.getElementById("videoConfText").innerText = videoConf + "%";
        })
        .catch(() => resultBox.innerHTML = "❌ Fusion analysis failed");
}

// ---------- LANDING → DASHBOARD ----------
function enterDashboard() {
    const landing = document.getElementById("landingScreen");
    const dashboard = document.getElementById("dashboard");

    landing.style.opacity = "0";
    setTimeout(() => {
        landing.style.display = "none";
        dashboard.classList.remove("hidden");
    }, 600);
}

function toggleDecisionFlow() {
    const content = document.getElementById("decisionContent");
    const arrow = document.getElementById("decisionArrow");
    const header = arrow.closest(".explainability-header");

    content.classList.toggle("hidden");
    header.classList.toggle("open");

    arrow.innerText = content.classList.contains("hidden") ? "▼" : "▲";
}

