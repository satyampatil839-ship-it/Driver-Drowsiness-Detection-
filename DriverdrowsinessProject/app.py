"""
AI Driver Drowsiness and Distraction Management Dashboard (Step 4)
==================================================================
Interactive Streamlit Fleet Telemetry Station featuring:
  - Real-time Webcam Feed with Automotive HUD Overlays
  - Granular Drowsiness States: Alert | Sluggish | Micro-Sleep (1.5-3.0s) | Prolonged Sleep
  - Distraction Detection: Road Focused | Phone in Hand (Texting) | Phone to Ear (Calling) | Gaze Away
  - Real-time Driver Risk Index (DRI: 0 - 100%) Gauge & Telemetry
  - Browser Speech Synthesis Voice Alarms & Dual-Tone Chimes
  - Blackbox Incident Auto-Snapshot Logger & Exportable Trip Report CSV
"""

import sys
from pathlib import Path
import time
from datetime import datetime
import collections

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Add project root to sys.path
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

from multimodal_engine import MultimodalFusionEngine

# Create incidents directory for auto-snapshots
INCIDENTS_DIR = PROJECT_DIR / "incidents"
INCIDENTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="GuardianAI - Driver Drowsiness & Distraction Telemetry",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-Tech Automotive ADAS Styling
st.markdown("""
<style>
    /* Dark Cockpit Theme */
    .stApp {
        background-color: #0c0f17;
        color: #e2e8f0;
    }
    .stMetric {
        background: #151a26;
        border: 1px solid #2d3748;
        padding: 12px 18px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4);
    }
    .status-badge-safe {
        background-color: #064e3b;
        color: #34d399;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
    .status-badge-warn {
        background-color: #78350f;
        color: #fbbf24;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
    .status-badge-danger {
        background-color: #7f1d1d;
        color: #f87171;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Voice Alarm Dispatcher (HTML5 Web Speech API)
# -----------------------------------------------------------------------------
audio_alert_placeholder = st.empty()

def trigger_voice_alarm(message: str):
    """Dispatches a voice alert directly through the user's browser/speakers."""
    js_code = f"""
    <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance("{message}");
            utterance.rate = 1.1;
            utterance.pitch = 1.2;
            utterance.volume = 1.0;
            window.speechSynthesis.speak(utterance);
        }}
    </script>
    """
    audio_alert_placeholder.empty()
    with audio_alert_placeholder:
        components.html(js_code, height=0, width=0)


# -----------------------------------------------------------------------------
# Cache Model Initialization for Instant Startup
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing AI Telemetry Models...")
def get_multimodal_engine():
    return MultimodalFusionEngine()


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "incident_log" not in st.session_state:
    st.session_state.incident_log = []

if "total_microsleep_count" not in st.session_state:
    st.session_state.total_microsleep_count = 0

if "total_phone_distraction_count" not in st.session_state:
    st.session_state.total_phone_distraction_count = 0

if "last_voice_alert_time" not in st.session_state:
    st.session_state.last_voice_alert_time = 0.0

if "history_ear" not in st.session_state:
    st.session_state.history_ear = collections.deque(maxlen=60)
    st.session_state.history_dri = collections.deque(maxlen=60)


# -----------------------------------------------------------------------------
# Sidebar: Controls & Sensitivity Thresholds
# -----------------------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=64)
st.sidebar.title("GuardianAI Telemetry")
st.sidebar.caption("Driver Drowsiness & Distraction ADAS")

st.sidebar.markdown("---")
st.sidebar.subheader("🕹️ Live Stream Controls")
run_monitoring = st.sidebar.toggle("🟢 Activate Live Monitoring", value=False)
cam_index = st.sidebar.number_input("Camera Device Index", min_value=0, max_value=4, value=0, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Detection Thresholds")
ear_thresh = st.sidebar.slider("Eye Closure Threshold (EAR)", 0.15, 0.28, 0.21, 0.01)
microsleep_sec = st.sidebar.slider("Micro-Sleep Trigger (Seconds)", 1.0, 3.0, 1.5, 0.1)
phone_conf = st.sidebar.slider("Phone Detection Sensitivity", 0.25, 0.70, 0.35, 0.05)
yawn_thresh = st.sidebar.slider("Yawn Threshold (MAR)", 0.45, 0.75, 0.58, 0.01)

st.sidebar.markdown("---")
st.sidebar.subheader("🔊 Audio Alerts & Blackbox")
enable_voice_alerts = st.sidebar.checkbox("Enable Browser Voice Alarms", value=True)
enable_auto_snapshot = st.sidebar.checkbox("Auto-Capture Incident Snapshots", value=True)

if st.sidebar.button("🗑️ Clear Incident Log"):
    st.session_state.incident_log = []
    st.session_state.total_microsleep_count = 0
    st.session_state.total_phone_distraction_count = 0
    st.sidebar.success("Log reset!")


# -----------------------------------------------------------------------------
# Main Dashboard Header & KPI Bar
# -----------------------------------------------------------------------------
st.title("🛡️ Driver Drowsiness & Distraction Management System")
st.markdown(
    r"**Multi-Modal AI ADAS** combining **PyTorch Deep CNN** (89.5% acc), "
    r"**MediaPipe 3D Mesh** (EAR + MAR + PnP Pose), and **SSDLite Phone Detection**."
)

# Top KPI Metric Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    state_placeholder = st.empty()
    state_placeholder.metric("Current State", "STANDBY", "System Idle")

with kpi2:
    dri_placeholder = st.empty()
    dri_placeholder.metric("Driver Risk Index (DRI)", "0%", "Normal")

with kpi3:
    ear_placeholder = st.empty()
    ear_placeholder.metric("Eye Aspect Ratio (EAR)", "0.000", "0.0s Closed")

with kpi4:
    phone_placeholder = st.empty()
    phone_placeholder.metric("Phone Distraction", "NO PHONE", "Focused")

st.markdown("---")


# -----------------------------------------------------------------------------
# Video Feed and Live Telemetry Layout
# -----------------------------------------------------------------------------
col_video, col_telemetry = st.columns([1.6, 1.0])

with col_video:
    st.subheader("📹 Real-Time ADAS In-Cabin Feed")
    video_placeholder = st.empty()

with col_telemetry:
    st.subheader("📊 Live Telemetry & Dynamics")
    
    # Live Trend Line Chart
    chart_placeholder = st.empty()

    # Detailed Sub-Metrics
    sub1, sub2 = st.columns(2)
    with sub1:
        mar_metric = st.empty()
        mar_metric.metric("Mouth Opening (MAR)", "0.000", "Normal")
        pitch_metric = st.empty()
        pitch_metric.metric("Head Pitch (Nod)", "0°", "Upright")
    with sub2:
        cnn_metric = st.empty()
        cnn_metric.metric("CNN Fatigue Prob", "0%", "Step 1 Model")
        yaw_metric = st.empty()
        yaw_metric.metric("Head Yaw (Gaze)", "0°", "Center")

st.markdown("---")


# -----------------------------------------------------------------------------
# Bottom Section: Blackbox Incident Event Log & Trip Summary
# -----------------------------------------------------------------------------
st.subheader("📋 Blackbox Incident Log & Fleet Analytics")
log_col1, log_col2 = st.columns([2.0, 1.0])

with log_col1:
    log_table_placeholder = st.empty()

with log_col2:
    st.markdown("### 🚘 Session Statistics")
    stat_microsleep = st.empty()
    stat_phone = st.empty()
    
    # Download report button (rendered cleanly once)
    if len(st.session_state.incident_log) > 0:
        df_export = pd.DataFrame(st.session_state.incident_log)
        csv_bytes = df_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Session Report (CSV)",
            data=csv_bytes,
            file_name=f"driver_session_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            key="btn_download_session_csv",
        )


# -----------------------------------------------------------------------------
# Helper: Update Incident Table & Dynamic Metrics
# -----------------------------------------------------------------------------
def render_incident_table():
    if len(st.session_state.incident_log) > 0:
        df = pd.DataFrame(st.session_state.incident_log)
        log_table_placeholder.dataframe(
            df.sort_values(by="Timestamp", ascending=False),
            use_container_width=True,
            height=220,
        )
    else:
        log_table_placeholder.info("No safety infractions detected yet in this session. Safe driving!")

    stat_microsleep.metric("Total Micro-Sleep Events", st.session_state.total_microsleep_count)
    stat_phone.metric("Total Phone Distractions", st.session_state.total_phone_distraction_count)


render_incident_table()


# -----------------------------------------------------------------------------
# Main Video Processing Loop
# -----------------------------------------------------------------------------
if run_monitoring:
    # Get cached engine
    try:
        engine = get_multimodal_engine()
        # Update dynamic runtime thresholds from sidebar
        engine.ear_threshold = ear_thresh
        engine.mar_threshold = yawn_thresh
        engine.microsleep_min_duration = microsleep_sec
        engine.distraction_detector.phone_conf_threshold = phone_conf
    except Exception as e:
        st.error(f"Failed to initialize Multimodal Fusion Engine: {e}")
        st.stop()

    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.error(f"Cannot access camera at index {cam_index}. Please check device index.")
        st.stop()

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Incident debounce timestamps
    last_logged_microsleep = 0.0
    last_logged_phone = 0.0
    frame_counter = 0

    try:
        while run_monitoring:
            ret, frame = cap.read()
            if not ret:
                st.warning("Frame read failed. Exiting camera stream...")
                break

            frame = cv2.flip(frame, 1)
            now_ts = time.time()
            frame_counter += 1

            # Run Multimodal Inference
            res = engine.process_frame(frame)
            hud_frame = engine.draw_hud(frame, res)

            # ---------------------------------------------------------------------
            # 1. Update Video Frame (Every Frame)
            # ---------------------------------------------------------------------
            rgb_frame = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # ---------------------------------------------------------------------
            # 2. Update Telemetry Metrics (Every 4 frames to ensure smooth websocket rate)
            # ---------------------------------------------------------------------
            if frame_counter % 4 == 0:
                st.session_state.history_ear.append(res["ear"])
                st.session_state.history_dri.append(res["dri_score"])

                # State Badge
                if res["is_critical_alert"]:
                    badge_html = f"<div class='status-badge-danger'>🚨 {res['drowsiness_state']}</div>"
                    state_placeholder.markdown(f"**Status:** {badge_html}", unsafe_allow_html=True)
                elif res["drowsiness_severity"] == "MEDIUM" or res["distraction_severity"] == "MEDIUM":
                    state_badge = res["drowsiness_state"] if res["drowsiness_severity"] == "MEDIUM" else res["distraction_state"]
                    badge_html = f"<div class='status-badge-warn'>⚠️ {state_badge}</div>"
                    state_placeholder.markdown(f"**Status:** {badge_html}", unsafe_allow_html=True)
                else:
                    badge_html = "<div class='status-badge-safe'>🟢 Driver Attentive</div>"
                    state_placeholder.markdown(f"**Status:** {badge_html}", unsafe_allow_html=True)

                # Driver Risk Index
                dri_delta = "CRITICAL HAZARD" if res["dri_score"] >= 65 else ("CAUTION" if res["dri_score"] >= 35 else "NORMAL")
                dri_placeholder.metric("Driver Risk Index (DRI)", f"{res['dri_score']:.0f}%", dri_delta)

                # EAR & Phone
                ear_placeholder.metric(
                    "Eye Aspect Ratio (EAR)",
                    f"{res['ear']:.3f}",
                    f"{res['eye_closed_duration']:.1f}s Closed" if res["eye_closed_duration"] > 0 else "Eyes Open",
                )
                phone_status_str = res["distraction_state"]
                phone_placeholder.metric(
                    "Phone Distraction",
                    "PHONE DETECTED" if res["distraction_res"]["phone_detected"] else "FOCUSED",
                    phone_status_str,
                )

                # Sub-Metrics
                mar_metric.metric("Mouth Opening (MAR)", f"{res['mar']:.3f}", f"{res['yawn_duration']:.1f}s Yawn" if res["yawn_duration"] > 0 else "Normal")
                pitch_metric.metric("Head Pitch (Nod)", f"{res['pitch']:.0f}°", "Head Nodding" if abs(res["pitch"]) > 15 else "Upright")
                cnn_metric.metric("CNN Fatigue Prob", f"{res['cnn_fatigue_prob']*100:.0f}%", f"{res['drowsiness_state']}")
                yaw_metric.metric("Head Yaw (Gaze)", f"{res['yaw']:.0f}°", "Looking Away" if abs(res["yaw"]) > 28 else "Center")

                # Trend Chart
                if len(st.session_state.history_dri) > 1:
                    chart_df = pd.DataFrame({
                        "Driver Risk Index (%)": list(st.session_state.history_dri),
                        "EAR (x100)": [v * 100 for v in st.session_state.history_ear],
                    })
                    chart_placeholder.line_chart(chart_df, height=180)

            # ---------------------------------------------------------------------
            # 3. Voice Alarms & Blackbox Incident Logging
            # ---------------------------------------------------------------------
            time_since_last_alert = now_ts - st.session_state.last_voice_alert_time

            # Check for Micro-Sleep Incident
            if res["eye_closed_duration"] >= microsleep_sec:
                if time_since_last_alert > 3.5:
                    if enable_voice_alerts:
                        trigger_voice_alarm("Warning! Micro-sleep detected! Keep your eyes on the road!")
                    st.session_state.last_voice_alert_time = now_ts

                if (now_ts - last_logged_microsleep) > 4.0:
                    last_logged_microsleep = now_ts
                    st.session_state.total_microsleep_count += 1
                    
                    # Auto-Snapshot
                    snapshot_path = "N/A"
                    if enable_auto_snapshot:
                        snap_name = f"microsleep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        snap_file = INCIDENTS_DIR / snap_name
                        cv2.imwrite(str(snap_file), hud_frame)
                        snapshot_path = snap_name

                    st.session_state.incident_log.append({
                        "Timestamp": datetime.now().strftime("%H:%M:%S"),
                        "Infraction": "Micro-Sleep Episode",
                        "Duration": f"{res['eye_closed_duration']:.1f}s",
                        "Severity": "CRITICAL",
                        "Risk Index": f"{res['dri_score']:.0f}%",
                        "Snapshot": snapshot_path,
                    })
                    render_incident_table()

            # Check for Phone Distraction Incident
            elif res["distraction_res"]["is_distracted"]:
                if time_since_last_alert > 3.5:
                    if enable_voice_alerts:
                        trigger_voice_alarm("Alert! Put down your mobile phone while driving!")
                    st.session_state.last_voice_alert_time = now_ts

                if (now_ts - last_logged_phone) > 4.0:
                    last_logged_phone = now_ts
                    st.session_state.total_phone_distraction_count += 1

                    # Auto-Snapshot
                    snapshot_path = "N/A"
                    if enable_auto_snapshot:
                        snap_name = f"phone_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        snap_file = INCIDENTS_DIR / snap_name
                        cv2.imwrite(str(snap_file), hud_frame)
                        snapshot_path = snap_name

                    st.session_state.incident_log.append({
                        "Timestamp": datetime.now().strftime("%H:%M:%S"),
                        "Infraction": res["distraction_state"],
                        "Duration": f"{res['distraction_res']['duration']:.1f}s",
                        "Severity": "HIGH",
                        "Risk Index": f"{res['dri_score']:.0f}%",
                        "Snapshot": snapshot_path,
                    })
                    render_incident_table()

            # Pace loop for smooth frame rates (~30 FPS)
            time.sleep(0.02)

    finally:
        cap.release()
else:
    video_placeholder.info(
        "👋 Welcome to GuardianAI Driver Telemetry Dashboard.\n\n"
        "Click **'🟢 Activate Live Monitoring'** in the left sidebar to launch your webcam stream."
    )
