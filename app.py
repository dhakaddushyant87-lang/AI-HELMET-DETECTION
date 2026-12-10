
import streamlit as st
import cv2
import av
import pandas as pd
import threading
from datetime import datetime
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

# Page configuration
st.set_page_config(
    page_title="AI Helmet Detection System",
    page_icon="🏍️",
    layout="wide"
)

# Custom Dark Dashboard Theme
st.markdown("""
<style>
.stApp {
    background-color: #0E1624;
    color: #F1F5F9;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}
h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}
[data-testid="stMetric"] {
    background-color: #1B293B;
    border: 1px solid #304158;
    padding: 18px;
    border-radius: 12px;
}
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
[data-testid="stDataFrame"] {
    border: 1px solid #304158;
    border-radius: 10px;
}
hr {
    border-color: #304158;
}
</style>
""", unsafe_allow_html=True)

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("models/helmet_baseline.pt")

model = load_model()

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard heading
st.title("🏍️ AI Helmet Detection System")
st.caption("Computer Vision Based Road Safety & Smart Ignition Simulation")

st.divider()

# ==========================================
# WEBCAM VIDEO PROCESSOR
# ==========================================

class HelmetProcessor(VideoProcessorBase):

    def __init__(self):
        self.lock = threading.Lock()

        self.pending_category = None
        self.stable_frames = 0
        self.last_category = None

        self.history = []
        self.latest_category = "Waiting for camera"
        self.latest_status = "CHECK AGAIN"
        self.latest_confidence = 0.0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        img = cv2.resize(img, (640, 480))

        results = model(
            img,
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

        elif any(
            name == "helmet" or name.endswith("-helmet")
            for name in detected_classes
        ):
            category = "Helmet"
            status = "IGNITION UNLOCKED"

        else:
            category = "Unclear"
            status = "CHECK AGAIN"

        confidence = (
            max(boxes.conf.cpu().tolist())
            if boxes is not None and len(boxes) > 0
            else 0.0
        )

        # Stable detection history
        with self.lock:

            self.latest_category = category
            self.latest_status = status
            self.latest_confidence = confidence

            if category == "Unclear":

                self.pending_category = None
                self.stable_frames = 0

            else:

                if category == self.pending_category:
                    self.stable_frames += 1
                else:
                    self.pending_category = category
                    self.stable_frames = 1

                if (
                    self.stable_frames >= 3
                    and category != self.last_category
                ):

                    self.history.insert(0, {
                        "Time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        "Detection": category,
                        "Ignition Status": status,
                        "Confidence": f"{confidence * 100:.1f}%"
                    })

                    self.last_category = category

        # Draw YOLO detections
        annotated_frame = results[0].plot()

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

    def get_snapshot(self):

        with self.lock:
            return {
                "category": self.latest_category,
                "status": self.latest_status,
                "confidence": self.latest_confidence,
                "history": self.history.copy()
            }


# ==========================================
# LIVE WEBCAM DETECTION
# ==========================================

st.divider()
st.subheader("🎥 Live Webcam Detection")

st.info(
    "Click START to activate your camera. "
    "Allow camera permission when your browser asks."
)

@st.fragment(run_every=1)
def live_detection():

    ctx = webrtc_streamer(
        key="helmet-live-detection",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=HelmetProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480}
            },
            "audio": False
        },
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        async_processing=True
    )

    if ctx.video_processor:

        data = ctx.video_processor.get_snapshot()

        st.session_state.history = data["history"]

        category = data["category"]
        status = data["status"]
        confidence = data["confidence"]

        st.subheader("Detection Result")

        if category == "Helmet":
            st.success("🟢 IGNITION UNLOCKED — Helmet detected")

        elif category == "No Helmet":
            st.error("🔴 IGNITION LOCKED — No helmet detected")

        elif category == "Unclear":
            st.warning("🟡 CHECK AGAIN — No clear detection")

        st.metric(
            "Live Detection Confidence",
            f"{confidence * 100:.1f}%"
        )

    else:
        st.info("Camera is not running. Press START above.")


live_detection()

# ==========================================
# DASHBOARD STATISTICS
# ==========================================

st.subheader("📊 Detection Statistics")

history = st.session_state.history

helmet_count = sum(
    1 for item in history
    if item["Detection"] == "Helmet"
)

no_helmet_count = sum(
    1 for item in history
    if item["Detection"] == "No Helmet"
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Detections", len(history))
col2.metric("Helmet Detected", helmet_count)
col3.metric("No Helmet Detected", no_helmet_count)

st.divider()

# ==========================================
# DETECTION HISTORY
# ==========================================

st.subheader("📋 Detection History")

if history:

    df = pd.DataFrame(history)

    st.dataframe(
        df,
        use_container_width=True
    )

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
    st.info("No detection history yet. Start live detection to begin.")

st.divider()

st.caption(
    "Note: This project demonstrates simulated ignition control only. "
    "It does not control a real motorcycle."
)

