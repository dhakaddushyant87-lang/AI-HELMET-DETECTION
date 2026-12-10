
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
from datetime import datetime
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="AI Helmet Detection System",
    page_icon="🏍️",
    layout="wide"
)

# Custom Dark Dashboard Theme
st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0E1624;
    color: #F1F5F9;
}

/* Main content area */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #1B293B;
    border: 1px solid #304158;
    padding: 18px;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background-color: #1769D2;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #2584F5;
    color: white;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #304158;
    border-radius: 10px;
}

/* Caption */
.stCaption {
    color: #94A3B8;
}

/* Dividers */
hr {
    border-color: #304158;
}

</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return YOLO("models/helmet_baseline.pt")

model = load_model()

# Store detection history
if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard heading
st.title("🏍️ AI Helmet Detection System")
st.caption("Computer Vision Based Road Safety & Smart Ignition Simulation")

st.divider()

# ==========================================
# LIVE WEBCAM DETECTION
# ==========================================

st.divider()
st.subheader("🎥 Live Webcam Detection")

# Initialize live detection state
defaults = {
    "live_running": False,
    "live_camera": None,
    "last_live_category": None,
    "pending_category": None,
    "stable_frames": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Start and Stop buttons
col_start, col_stop = st.columns(2)

with col_start:
    if st.button("▶️ Start Live Detection"):
        st.session_state.live_running = True
        st.session_state.last_live_category = None
        st.session_state.pending_category = None
        st.session_state.stable_frames = 0

with col_stop:
    if st.button("⏹️ Stop Live Detection"):
        st.session_state.live_running = False


@st.fragment(run_every=0.5)
def live_detection():

    if not st.session_state.live_running:

        if st.session_state.live_camera is not None:
            st.session_state.live_camera.release()
            st.session_state.live_camera = None

        st.info("Live detection is stopped.")
        return

    # Open webcam
    if st.session_state.live_camera is None:
        camera = cv2.VideoCapture(0)

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        st.session_state.live_camera = camera

    camera = st.session_state.live_camera

    if not camera.isOpened():
        st.error("Unable to access webcam.")
        camera.release()
        st.session_state.live_camera = None
        st.session_state.live_running = False
        return

    # Capture frame
    success, frame = camera.read()

    if not success:
        st.warning("Unable to capture webcam frame.")
        return

    # Resize frame for faster processing
    frame = cv2.resize(frame, (640, 480))

    # YOLO prediction with smaller image size
    results = model(
        frame,
        conf=0.45,
        imgsz=416,
        verbose=False
    )

    boxes = results[0].boxes

    detected_classes = []

    if boxes is not None and len(boxes) > 0:
        for class_id in boxes.cls.cpu().tolist():

            class_name = model.names[int(class_id)]

            class_name = class_name.lower().replace(
                "_", "-"
            ).replace(" ", "-")

            detected_classes.append(class_name)

    # Safety-first decision
    if any("no-helmet" in name for name in detected_classes):
        category = "No Helmet"
        status = "IGNITION LOCKED"

    elif "helmet" in detected_classes:
        category = "Helmet"
        status = "IGNITION UNLOCKED"

    else:
        category = "Unclear"
        status = "CHECK AGAIN"

    confidence = (
        max(boxes.conf.cpu().tolist())
        if boxes is not None and len(boxes) > 0
        else 0
    )

    # Display annotated frame
    annotated_frame = results[0].plot()

    annotated_frame = cv2.cvtColor(
        annotated_frame,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        annotated_frame,
        caption="Live Webcam Detection",
        use_container_width=True
    )

    # Display ignition status
    if category == "Helmet":
        st.success("🟢 IGNITION UNLOCKED — Helmet detected")

    elif category == "No Helmet":
        st.error("🔴 IGNITION LOCKED — No helmet detected")

    else:
        st.warning("🟡 CHECK AGAIN — No clear detection")

    st.metric(
        "Live Detection Confidence",
        f"{confidence * 100:.1f}%"
    )

    # ======================================
    # STABLE DETECTION HISTORY
    # Require 3 consecutive matching frames
    # ======================================

    if category == "Unclear":
        st.session_state.pending_category = None
        st.session_state.stable_frames = 0

    else:
        if category == st.session_state.pending_category:
            st.session_state.stable_frames += 1
        else:
            st.session_state.pending_category = category
            st.session_state.stable_frames = 1

        if st.session_state.stable_frames >= 3:

            if category != st.session_state.last_live_category:

                st.session_state.history.insert(0, {
                    "Time": datetime.now().strftime(
                        "%d-%m-%Y %H:%M:%S"
                    ),
                    "Detection": category,
                    "Ignition Status": status,
                    "Confidence": f"{confidence * 100:.1f}%"
                })

                st.session_state.last_live_category = category


# Run live detection
live_detection()

# Dashboard statistics
st.subheader("📊 Detection Statistics")

history = st.session_state.history

helmet_count = sum(
    1 for item in history if item["Detection"] == "Helmet"
)

no_helmet_count = sum(
    1 for item in history if item["Detection"] == "No Helmet"
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Detections", len(history))
col2.metric("Helmet Detected", helmet_count)
col3.metric("No Helmet Detected", no_helmet_count)

st.divider()

# Detection history
st.subheader("📋 Detection History")

if history:
    df = pd.DataFrame(history)
    st.dataframe(df, use_container_width=True)

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download CSV",
        data=csv_data,
        file_name="helmet_detection_history.csv",
        mime="text/csv"
    )

    if st.button("Clear Detection History"):
        st.session_state.history = []
        st.rerun()
else:
    st.info("No detection history yet. Capture and analyze an image.")

st.divider()

st.caption(
    "Note: This project demonstrates simulated ignition control only. "
    "It does not control a real motorcycle."
)
