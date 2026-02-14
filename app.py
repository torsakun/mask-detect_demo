import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import threading
from datetime import datetime
import plotly.express as px
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av
from tensorflow import keras

# =============================
# CONFIG
# =============================
st.set_page_config(page_title="AI Mask Monitoring", layout="wide")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg,#0f172a,#1e40af);
    color:white;
    padding:1.2rem;
    border-radius:15px;
    margin-bottom:1rem;
}
video {
    max-width: 100% !important;
    height: auto !important;
}
.metric-card {
    background:white;
    padding:1rem;
    border-radius:12px;
    box-shadow:0 2px 8px rgba(0,0,0,.08);
}
</style>
""", unsafe_allow_html=True)

# =============================
# SESSION STATE
# =============================
if "logs" not in st.session_state:
    st.session_state.logs = []

if "last_log_time" not in st.session_state:
    st.session_state.last_log_time = 0.0

# =============================
# LOAD MODEL
# =============================
@st.cache_resource
def load_model():
    return keras.models.load_model("models/mask_detector.h5")

model = load_model()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =============================
# DETECT FUNCTION
# =============================
def detect_mask(image, threshold=0.5):
    img_size = 128
    labels = ["No Mask", "With Mask"]
    colors = [(0, 0, 255), (0, 255, 0)]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    results = []

    for (x, y, w, h) in faces:
        face_img = image[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (img_size, img_size))
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)

        prediction = model.predict(face_img, verbose=0)[0][0]
        label_idx = 1 if prediction > threshold else 0
        label = labels[label_idx]
        confidence = prediction if label_idx == 1 else (1 - prediction)
        color = colors[label_idx]

        cv2.rectangle(image, (x, y), (x+w, y+h), color, 3)
        cv2.putText(image,
                    f"{label}: {confidence*100:.1f}%",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2)

        results.append(label_idx)

    return image, results, len(faces)

# =============================
# VIDEO PROCESSOR
# =============================
class VideoProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.stats = {"faces":0,"with_mask":0,"without_mask":0}

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        result_img, results, num_faces = detect_mask(image)

        with_mask = sum(1 for r in results if r == 1)
        without_mask = num_faces - with_mask

        with self.lock:
            self.stats = {
                "faces": num_faces,
                "with_mask": with_mask,
                "without_mask": without_mask
            }

        return av.VideoFrame.from_ndarray(result_img, format="bgr24")

    def get_stats(self):
        with self.lock:
            return dict(self.stats)

# =============================
# SIDEBAR
# =============================
st.sidebar.title("Control Panel")
page = st.sidebar.radio("Navigate", ["Detection","Reports","Logs"])
threshold = st.sidebar.slider("Threshold",0.0,1.0,0.5,0.05)

# =============================
# PAGE: DETECTION
# =============================
if page == "Detection":

    st.markdown('<div class="hero"><h2>AI Mask Monitoring System</h2></div>', unsafe_allow_html=True)

    ctx = webrtc_streamer(
        key="mask",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
                "frameRate": {"ideal": 30},
            },
            "audio": False,
        },
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }
    )

    stats_placeholder = st.empty()

    if ctx.video_processor:
        while ctx.state.playing:
            stats = ctx.video_processor.get_stats()

            faces = stats["faces"]
            with_mask = stats["with_mask"]
            without_mask = stats["without_mask"]
            compliance = (with_mask/faces*100) if faces>0 else 0

            with stats_placeholder.container():
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Faces",faces)
                c2.metric("With Mask",with_mask)
                c3.metric("Without Mask",without_mask)
                c4.metric("Compliance",f"{compliance:.1f}%")

            current_time = time.time()
            if faces>0 and current_time - st.session_state.last_log_time > 3:
                st.session_state.logs.append({
                    "timestamp": datetime.now(),
                    "faces": faces,
                    "with_mask": with_mask,
                    "without_mask": without_mask,
                    "compliance": compliance
                })
                st.session_state.last_log_time = current_time

            time.sleep(0.4)

# =============================
# PAGE: REPORTS
# =============================
elif page == "Reports":

    st.markdown('<div class="hero"><h2>Compliance Reports</h2></div>', unsafe_allow_html=True)

    if len(st.session_state.logs)==0:
        st.info("No data yet.")
    else:
        df = pd.DataFrame(st.session_state.logs)

        fig = px.line(df, x="timestamp", y="compliance",
                      title="Compliance Over Time")
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(df, x="timestamp",
                      y=["with_mask","without_mask"],
                      barmode="group")
        st.plotly_chart(fig2, use_container_width=True)

# =============================
# PAGE: LOGS
# =============================
else:

    st.markdown('<div class="hero"><h2>Detection Logs</h2></div>', unsafe_allow_html=True)

    if len(st.session_state.logs)==0:
        st.info("No logs recorded yet.")
    else:
        df = pd.DataFrame(st.session_state.logs)
        st.dataframe(df.sort_values("timestamp",ascending=False),
                     use_container_width=True)

        csv = df.to_csv(index=False).encode()
        st.download_button("Download CSV",
                           csv,
                           "mask_logs.csv",
                           "text/csv")

        if st.button("Clear Logs"):
            st.session_state.logs = []
            st.rerun()