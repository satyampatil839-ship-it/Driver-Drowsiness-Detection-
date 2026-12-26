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
import tempfile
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
st.sidebar.subheader("🕹️ Input Source & Controls")
input_mode = st.sidebar.radio(
    "Select Input Mode",
    options=[
        "📤 Upload Video (Cloud Ready)",
        "📸 Browser Camera (Snapshot)",
        "📹 Local Webcam (Live Desktop)",
    ],
    index=0,
    help=(
        "Use Upload Video or Browser Camera when running on the cloud. "
        "Use Local Webcam when running locally on your own laptop."
    ),
)

run_monitoring = False
cam_index = 0
frame_stride = 2

if input_mode == "📹 Local Webcam (Live Desktop)":
    run_monitoring = st.sidebar.toggle("🟢 Activate Live Monitoring", value=False)
    cam_index = st.sidebar.number_input("Camera Device Index", min_value=0, max_value=4, value=0, step=1)
elif input_mode == "📤 Upload Video (Cloud Ready)":
    frame_stride = st.sidebar.slider(
        "Process Every Nth Frame",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        help="Higher values analyze uploaded videos faster on CPU servers.",
    )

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
    download_placeholder = st.empty()


# -----------------------------------------------------------------------------
# Helpers: Engine Configuration, Telemetry UI & Incident Logging
# -----------------------------------------------------------------------------
def load_configured_engine():
    engine = get_multimodal_engine()
    engine.ear_threshold = ear_thresh
    engine.mar_threshold = yawn_thresh
    engine.microsleep_min_duration = microsleep_sec
    engine.distraction_detector.phone_conf_threshold = phone_conf
    return engine


def reset_engine_timers(engine):
    """Clears temporal state timers between independent videos or snapshots."""
    engine.eye_closed_start_time = None
    engine.eye_closed_duration = 0.0
    engine.yawn_start_time = None
    engine.yawn_duration = 0.0
    engine.gaze_away_start_time = None
    engine.gaze_away_duration = 0.0
    engine.distraction_detector.distraction_start_time = None
    engine.distraction_detector.last_detection_time = None
    engine.distraction_detector.current_duration = 0.0


def resize_frame(frame_bgr: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Caps wide video frames to max_width for responsive CPU inference."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        return cv2.resize(frame_bgr, (max_width, int(h * scale)))
    return frame_bgr


def update_telemetry_ui(res):
    """Updates KPI badges, sub-metrics, and trend chart from a frame result."""
    st.session_state.history_ear.append(res["ear"])
    st.session_state.history_dri.append(res["dri_score"])

    # State Badge (shows actual hazard cause for critical alerts)
    if res["is_critical_alert"]:
        if res["eye_closed_duration"] >= microsleep_sec:
            crit_label = res["drowsiness_state"]
        elif res["distraction_res"]["is_distracted"]:
            crit_label = res["distraction_state"]
        elif res["drowsiness_severity"] in ("HIGH", "EMERGENCY"):
            crit_label = res["drowsiness_state"]
        elif res["distraction_severity"] == "HIGH":
            crit_label = res["distraction_state"]
        else:
            crit_label = f"High Risk (DRI: {res['dri_score']:.0f}%)"
        badge_html = f"<div class='status-badge-danger'>🚨 {crit_label}</div>"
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
    if res["eye_closed_duration"] > 0:
        ear_delta = f"{res['eye_closed_duration']:.1f}s Closed"
    elif res["face_detected"] and res["ear"] < ear_thresh:
        ear_delta = "Eyes Closed"
    else:
        ear_delta = "Eyes Open"
    ear_placeholder.metric(
        "Eye Aspect Ratio (EAR)",
        f"{res['ear']:.3f}",
        ear_delta,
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


def handle_incident_logging(res, hud_frame, now_ts, last_logged_microsleep, last_logged_phone, allow_voice=True):
    """Logs micro-sleep and phone distraction incidents and triggers voice alerts."""
    time_since_last_alert = now_ts - st.session_state.last_voice_alert_time

    # Check for Micro-Sleep Incident
    if res["eye_closed_duration"] >= microsleep_sec:
        if allow_voice and time_since_last_alert > 3.5:
            if enable_voice_alerts:
                trigger_voice_alarm("Warning! Micro-sleep detected! Keep your eyes on the road!")
            st.session_state.last_voice_alert_time = now_ts

        if (now_ts - last_logged_microsleep) > 4.0:
            last_logged_microsleep = now_ts
            st.session_state.total_microsleep_count += 1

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
        if allow_voice and time_since_last_alert > 3.5:
            if enable_voice_alerts:
                trigger_voice_alarm("Alert! Put down your mobile phone while driving!")
            st.session_state.last_voice_alert_time = now_ts

        if (now_ts - last_logged_phone) > 4.0:
            last_logged_phone = now_ts
            st.session_state.total_phone_distraction_count += 1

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

    return last_logged_microsleep, last_logged_phone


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


def render_download_button():
    if len(st.session_state.incident_log) > 0:
        df_export = pd.DataFrame(st.session_state.incident_log)
        csv_bytes = df_export.to_csv(index=False).encode("utf-8")
        download_placeholder.download_button(
            label="📥 Download Session Report (CSV)",
            data=csv_bytes,
            file_name=f"driver_session_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            key="btn_download_session_csv",
        )


render_incident_table()


# -----------------------------------------------------------------------------
# Main Processing Pipelines (Upload Video | Browser Camera | Local Webcam)
# -----------------------------------------------------------------------------
if input_mode == "📤 Upload Video (Cloud Ready)":
    with col_video:
        uploaded_video = st.file_uploader(
            "Upload a driver video clip (.mp4, .avi, .mov, .mkv)",
            type=["mp4", "avi", "mov", "mkv"],
            help="Works directly on cloud servers with no physical webcam required.",
        )
        analyze_clicked = st.button(
            "▶️ Analyze Uploaded Video",
            disabled=(uploaded_video is None),
            type="primary",
        )
        progress_bar = st.empty()

    if uploaded_video is None:
        video_placeholder.info(
            "👋 Welcome to **GuardianAI Driver Telemetry Dashboard**.\n\n"
            "Upload a short driver video clip above to run the full 5-modality AI pipeline "
            "(EAR, MAR, 3D Head Pose, DrowsinessCNN, and SSDLite Phone Detection).\n\n"
            "You can also switch to **📸 Browser Camera (Snapshot)** or "
            "**📹 Local Webcam (Live Desktop)** in the left sidebar."
        )
    elif analyze_clicked:
        try:
            engine = load_configured_engine()
            reset_engine_timers(engine)
        except Exception as e:
            st.error(f"Failed to initialize Multimodal Fusion Engine: {e}")
            st.stop()

        suffix = Path(uploaded_video.name).suffix or ".mp4"
        tmp_path = None
        cap = None
        last_logged_microsleep = 0.0
        last_logged_phone = 0.0
        processed_count = 0
        frame_idx = 0

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_video.getvalue())
                tmp_path = Path(tmp_file.name)

            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                st.error("Could not decode the uploaded video file. Please try another .mp4 clip.")
                st.stop()

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            bar = progress_bar.progress(0, text="Analyzing video frames...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if frame_stride > 1 and (frame_idx - 1) % frame_stride != 0:
                    continue

                frame = resize_frame(frame, max_width=640)
                processed_count += 1
                now_ts = time.time()

                res = engine.process_frame(frame)
                hud_frame = engine.draw_hud(frame, res)

                rgb_frame = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
                update_telemetry_ui(res)

                last_logged_microsleep, last_logged_phone = handle_incident_logging(
                    res,
                    hud_frame,
                    now_ts,
                    last_logged_microsleep,
                    last_logged_phone,
                    allow_voice=True,
                )

                if total_frames > 0:
                    pct = min(1.0, frame_idx / float(total_frames))
                    bar.progress(pct, text=f"Analyzing frame {frame_idx}/{total_frames}...")

            bar.progress(1.0, text=f"Analysis complete ({processed_count} frames processed).")
            st.success(f"Finished analyzing **{uploaded_video.name}** ({processed_count} frames evaluated).")
        finally:
            if cap is not None:
                cap.release()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    else:
        video_placeholder.info(
            f"Ready to analyze **{uploaded_video.name}**. Click **'▶️ Analyze Uploaded Video'** to start."
        )

elif input_mode == "📸 Browser Camera (Snapshot)":
    with col_video:
        camera_photo = st.camera_input(
            "Take a photo with your browser webcam",
            help="Works in any desktop or mobile browser, including cloud deployments.",
        )

    if camera_photo is not None:
        try:
            engine = load_configured_engine()
            reset_engine_timers(engine)
        except Exception as e:
            st.error(f"Failed to initialize Multimodal Fusion Engine: {e}")
            st.stop()

        file_bytes = np.frombuffer(camera_photo.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Could not read the captured camera image. Please try again.")
        else:
            frame = resize_frame(frame, max_width=640)
            res = engine.process_frame(frame)

            # In single-frame snapshot mode, temporal duration is always 0.0s,
            # so evaluate instantaneous EAR, MAR, and phone detections directly.
            if res["face_detected"] and res["ear"] < ear_thresh:
                res["drowsiness_state"] = "EYES CLOSED (DROWSINESS)"
                res["drowsiness_severity"] = "HIGH"
                res["dri_score"] = min(100.0, round(res["dri_score"] + 45.0, 1))
                res["is_critical_alert"] = True
            elif res["face_detected"] and res["mar"] > yawn_thresh:
                if res["drowsiness_severity"] == "LOW":
                    res["drowsiness_state"] = "YAWNING (EARLY FATIGUE)"
                    res["drowsiness_severity"] = "MEDIUM"
                res["dri_score"] = min(100.0, round(res["dri_score"] + 10.0, 1))

            if res["distraction_res"]["phone_detected"]:
                res["distraction_state"] = res["distraction_res"]["distraction_type"]
                res["distraction_severity"] = "HIGH"
                res["distraction_res"]["is_distracted"] = True
                res["dri_score"] = min(100.0, round(res["dri_score"] + 15.0, 1))
                res["is_critical_alert"] = True

            hud_frame = engine.draw_hud(frame, res)

            rgb_frame = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
            update_telemetry_ui(res)

            if res["is_critical_alert"] or res["distraction_res"]["phone_detected"]:
                snapshot_path = "N/A"
                if enable_auto_snapshot:
                    snap_name = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(INCIDENTS_DIR / snap_name), hud_frame)
                    snapshot_path = snap_name

                infraction_label = (
                    res["distraction_state"]
                    if res["distraction_res"]["phone_detected"]
                    else res["drowsiness_state"]
                )
                st.session_state.incident_log.append({
                    "Timestamp": datetime.now().strftime("%H:%M:%S"),
                    "Infraction": f"Snapshot: {infraction_label}",
                    "Duration": "Single Frame",
                    "Severity": "HIGH" if res["is_critical_alert"] else "MEDIUM",
                    "Risk Index": f"{res['dri_score']:.0f}%",
                    "Snapshot": snapshot_path,
                })
                render_incident_table()

            st.caption(
                "Note: Single-frame snapshot mode evaluates EAR, MAR, 3D Head Pose, CNN Fatigue Probability, "
                "and phone detection instantly. Continuous micro-sleep duration requires multi-frame video "
                "(use **Upload Video** or **Local Webcam**)."
            )
    else:
        video_placeholder.info(
            "📸 Click **Take Photo** above to test all 5 AI modalities using your browser's webcam."
        )

elif input_mode == "📹 Local Webcam (Live Desktop)":
    if run_monitoring:
        try:
            engine = load_configured_engine()
            reset_engine_timers(engine)
        except Exception as e:
            st.error(f"Failed to initialize Multimodal Fusion Engine: {e}")
            st.stop()

        cap = cv2.VideoCapture(int(cam_index))
        if not cap.isOpened():
            st.error(
                f"Cannot access camera at index {cam_index}. "
                "If this app is running on a cloud server (which has no physical webcam), "
                "please switch to **📤 Upload Video** or **📸 Browser Camera (Snapshot)** in the sidebar."
            )
            st.stop()

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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

                # Update Video Frame (Every Frame)
                rgb_frame = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                # Update Telemetry Metrics (Every 4 frames for smooth websocket rate)
                if frame_counter % 4 == 0:
                    update_telemetry_ui(res)

                # Voice Alarms & Blackbox Incident Logging
                last_logged_microsleep, last_logged_phone = handle_incident_logging(
                    res,
                    hud_frame,
                    now_ts,
                    last_logged_microsleep,
                    last_logged_phone,
                    allow_voice=True,
                )

                # Pace loop for smooth frame rates
                time.sleep(0.02)
        finally:
            cap.release()
    else:
        video_placeholder.info(
            "👋 Local Webcam mode selected.\n\n"
            "Toggle **'🟢 Activate Live Monitoring'** in the left sidebar to launch your laptop's webcam stream.\n\n"
            "*(Note: On cloud deployments, use **📤 Upload Video** or **📸 Browser Camera (Snapshot)** instead.)*"
        )

# Render CSV download button once after processing completes
render_download_button()
