import os
import math
import base64
import urllib.request
from typing import Dict, Any, Optional, List

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

app = FastAPI(title="PostureAI Backend", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# DOWNLOAD MEDIAPIPE MODELS AUTOMATICALLY IF MISSING
# =========================================================
MODEL_DIR = "/tmp/mediapipe_models"
os.makedirs(MODEL_DIR, exist_ok=True)

POSE_MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")
FACE_MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_models():
    if not os.path.exists(POSE_MODEL_PATH):
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
    if not os.path.exists(FACE_MODEL_PATH):
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)


ensure_models()

pose_options = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.45,
    min_pose_presence_confidence=0.45,
)
pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)

face_options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.45,
    min_face_presence_confidence=0.45,
)
face_landmarker = vision.FaceLandmarker.create_from_options(face_options)

# =========================================================
# SESSION BASELINES & SENSITIVE THRESHOLDS
# =========================================================
sessions: Dict[str, Dict[str, Any]] = {}

SLOUCH_DELTA_DEG = 7.0      # Sensitive: triggers if neck bends > 7 deg past baseline
DEFAULT_NECK_ANGLE = 18.0   # Fallback normal angle if user hasn't calibrated yet
PROXIMITY_RATIO = 1.18      # Triggers if shoulders expand 18% closer to webcam
EAR_THRESHOLD = 0.24        # Sensitive: triggers when eyes close or droop
MAR_THRESHOLD = 0.58        # Triggers on yawning
DISTRACTION_RATIO = 0.34    # Triggers when head turns significantly left/right


class FrameRequest(BaseModel):
    image: str
    session_id: Optional[str] = "default"


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(data_url)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def dist(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def compute_ear(face_lms) -> float:
    # Left eye landmarks (MediaPipe 468 mesh)
    l_v1 = dist(face_lms[160], face_lms[144])
    l_v2 = dist(face_lms[158], face_lms[153])
    l_h = dist(face_lms[33], face_lms[133]) + 1e-6
    left_ear = (l_v1 + l_v2) / (2.0 * l_h)

    # Right eye landmarks
    r_v1 = dist(face_lms[385], face_lms[380])
    r_v2 = dist(face_lms[387], face_lms[373])
    r_h = dist(face_lms[362], face_lms[263]) + 1e-6
    right_ear = (r_v1 + r_v2) / (2.0 * r_h)

    return round((left_ear + right_ear) / 2.0, 3)


def compute_mar(face_lms) -> float:
    v = dist(face_lms[13], face_lms[14])
    h = dist(face_lms[78], face_lms[308]) + 1e-6
    return round(v / h, 3)


def compute_posture_metrics(pose_lms):
    nose = pose_lms[0]
    l_ear = pose_lms[7]
    r_ear = pose_lms[8]
    l_sh = pose_lms[11]
    r_sh = pose_lms[12]

    mid_sh_x = (l_sh.x + r_sh.x) / 2.0
    mid_sh_y = (l_sh.y + r_sh.y) / 2.0
    mid_ear_x = (l_ear.x + r_ear.x) / 2.0
    mid_ear_y = (l_ear.y + r_ear.y) / 2.0

    # Neck forward / downward tilt angle relative to vertical torso axis
    dx = abs(mid_ear_x - mid_sh_x)
    dy = abs(mid_sh_y - mid_ear_y) + 1e-6
    forward_angle = math.degrees(math.atan2(dx, dy))

    # Also track nose-to-shoulder vertical drop ratio (catches head bending down toward desk)
    shoulder_width = dist(l_sh, r_sh) + 1e-6
    nose_drop_ratio = (nose.y - mid_sh_y) / shoulder_width

    # Combined effective neck bend angle
    effective_angle = round(forward_angle + max(0.0, (nose_drop_ratio + 0.55) * 45.0), 1)

    skeleton = {
        "0": {"x": round(nose.x, 4), "y": round(nose.y, 4)},
        "7": {"x": round(l_ear.x, 4), "y": round(l_ear.y, 4)},
        "8": {"x": round(r_ear.x, 4), "y": round(r_ear.y, 4)},
        "11": {"x": round(l_sh.x, 4), "y": round(l_sh.y, 4)},
        "12": {"x": round(r_sh.x, 4), "y": round(r_sh.y, 4)},
    }

    return effective_angle, round(shoulder_width, 4), skeleton


@app.get("/")
def health_check():
    return {"status": "ok", "service": "PostureAI Docker Backend", "scan_mode": "10s_sensitive"}


@app.post("/calibrate")
def calibrate(req: FrameRequest):
    frame = decode_base64_image(req.image)
    if frame is None:
        return {"success": False, "message": "Invalid camera frame received."}

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pose_res = pose_landmarker.detect(mp_image)

    if not pose_res.pose_landmarks:
        return {
            "success": False,
            "message": "No person detected. Keep your head and shoulders clearly visible in frame.",
        }

    neck_angle, sh_width, _ = compute_posture_metrics(pose_res.pose_landmarks[0])
    sessions[req.session_id] = {
        "neck_angle": neck_angle,
        "shoulder_width": sh_width,
    }

    return {
        "success": True,
        "baseline": sessions[req.session_id],
        "message": "Baseline posture saved successfully.",
    }


@app.post("/analyze")
def analyze(req: FrameRequest):
    frame = decode_base64_image(req.image)
    if frame is None:
        return {"person_present": False, "alerts": []}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 32.0:
        return {
            "too_dark": True,
            "person_present": False,
            "message": "Room is too dark or camera is covered. Please turn on lights.",
            "alerts": [],
        }

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose_landmarker.detect(mp_image)
    face_res = face_landmarker.detect(mp_image)

    if not pose_res.pose_landmarks and not face_res.face_landmarks:
        return {"person_present": False, "alerts": []}

    baseline = sessions.get(req.session_id)
    base_angle = baseline["neck_angle"] if baseline else DEFAULT_NECK_ANGLE
    base_sh_width = baseline["shoulder_width"] if baseline else None

    alerts: List[str] = []
    neck_angle = base_angle
    skeleton = {}
    ear = 0.30
    mar = 0.15

    # 1. Posture & Slouch Check
    if pose_res.pose_landmarks:
        neck_angle, sh_width, skeleton = compute_posture_metrics(pose_res.pose_landmarks[0])
        if (neck_angle - base_angle) > SLOUCH_DELTA_DEG:
            alerts.append("slouch")
        if base_sh_width and (sh_width / base_sh_width) > PROXIMITY_RATIO:
            alerts.append("proximity")

    # 2. Eye Drowsiness, Yawn & Head Distraction Check
    if face_res.face_landmarks:
        flms = face_res.face_landmarks[0]
        ear = compute_ear(flms)
        mar = compute_mar(flms)

        if ear < EAR_THRESHOLD:
            alerts.append("drowsy")
        if mar > MAR_THRESHOLD:
            alerts.append("yawn")

        # Horizontal head turn check (nose position relative to outer eye corners)
        left_edge = flms[234].x
        right_edge = flms[454].x
        face_span = abs(right_edge - left_edge) + 1e-6
        nose_offset = abs(flms[1].x - (left_edge + right_edge) / 2.0) / face_span
        if nose_offset > DISTRACTION_RATIO:
            alerts.append("distracted")

    return {
        "person_present": True,
        "too_dark": False,
        "alerts": alerts,
        "metrics": {
            "neck_angle": neck_angle,
            "baseline_angle": base_angle,
            "ear": ear,
            "mar": mar,
            "skeleton": skeleton,
        },
    }


@app.post("/reset")
def reset_session(req: FrameRequest):
    if req.session_id in sessions:
        del sessions[req.session_id]
    return {"success": True}
