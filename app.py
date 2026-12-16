import base64
import math
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="PostureAI Cloud Vision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

pose_detector = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=0,
    min_detection_confidence=0.5,
)
face_detector = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
)

calibration_store: Dict[str, Dict[str, float]] = {}

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]


class FrameRequest(BaseModel):
    image: str = ""
    session_id: str = "default"


def decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    if not data_url:
        return None
    try:
        encoded = data_url.split(",")[-1]
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def euclidean(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def compute_ear(landmarks, indices: List[int]) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    vertical = euclidean(p2, p6) + euclidean(p3, p5)
    horizontal = 2.0 * euclidean(p1, p4)
    return vertical / horizontal if horizontal > 1e-6 else 0.3


def compute_mar(landmarks) -> float:
    vertical = euclidean(landmarks[13], landmarks[14])
    horizontal = euclidean(landmarks[78], landmarks[308])
    return vertical / horizontal if horizontal > 1e-6 else 0.0


def extract_metrics(frame_bgr: np.ndarray) -> Dict:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pose_res = pose_detector.process(rgb)
    face_res = face_detector.process(rgb)

    if not pose_res.pose_landmarks:
        return {"person_present": False}

    pose = pose_res.pose_landmarks.landmark
    ear_x = (pose[7].x + pose[8].x) / 2.0
    ear_y = (pose[7].y + pose[8].y) / 2.0
    sh_x = (pose[11].x + pose[12].x) / 2.0
    sh_y = (pose[11].y + pose[12].y) / 2.0

    dy = max(sh_y - ear_y, 1e-4)
    dx = abs(ear_x - sh_x)
    neck_angle = math.degrees(math.atan(dx / dy))
    shoulder_width = euclidean(pose[11], pose[12])

    ear_val = 0.30
    mar_val = 0.10
    yaw_ratio = 1.0

    if face_res.multi_face_landmarks:
        face = face_res.multi_face_landmarks[0].landmark
        left_ear = compute_ear(face, LEFT_EYE_IDX)
        right_ear = compute_ear(face, RIGHT_EYE_IDX)
        ear_val = (left_ear + right_ear) / 2.0
        mar_val = compute_mar(face)

        d_left = euclidean(face[1], face[234])
        d_right = max(euclidean(face[1], face[454]), 1e-5)
        yaw_ratio = d_left / d_right

    skeleton_points = {
        str(idx): {"x": round(pose[idx].x, 3), "y": round(pose[idx].y, 3)}
        for idx in [0, 7, 8, 11, 12, 13, 14]
    }

    return {
        "person_present": True,
        "neck_angle": round(neck_angle, 2),
        "shoulder_width": round(shoulder_width, 4),
        "ear": round(ear_val, 3),
        "mar": round(mar_val, 3),
        "yaw_ratio": round(yaw_ratio, 2),
        "skeleton": skeleton_points,
    }


@app.get("/")
def health():
    return {"status": "PostureAI Vision API Running", "privacy": "0% video stored"}


@app.post("/calibrate")
def calibrate(req: FrameRequest):
    frame = decode_base64_image(req.image)
    if frame is None:
        return {"success": False, "message": "Invalid camera frame"}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 35.0:
        return {
            "success": False,
            "too_dark": True,
            "message": "Room is too dark to calibrate. Please turn on the lights.",
        }

    metrics = extract_metrics(frame)
    if not metrics.get("person_present"):
        return {"success": False, "message": "No person detected in frame."}

    calibration_store[req.session_id] = {
        "base_angle": metrics["neck_angle"],
        "base_width": metrics["shoulder_width"],
    }
    return {
        "success": True,
        "baseline": calibration_store[req.session_id],
        "message": "Posture baseline calibrated!",
    }


@app.post("/reset")
def reset_session(req: FrameRequest):
    calibration_store.pop(req.session_id, None)
    return {"success": True}


@app.post("/analyze")
def analyze(req: FrameRequest):
    frame = decode_base64_image(req.image)
    if frame is None:
        return {"status": "error", "message": "Invalid frame"}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    if brightness < 35.0:
        return {
            "status": "dark",
            "too_dark": True,
            "brightness": round(brightness, 1),
            "message": "Low light detected! Please turn on the lights or uncover your camera.",
        }

    metrics = extract_metrics(frame)
    if not metrics.get("person_present"):
        return {
            "status": "away",
            "person_present": False,
            "message": "User left the desk. Timer auto-paused.",
        }

    base = calibration_store.get(
        req.session_id,
        {"base_angle": metrics["neck_angle"], "base_width": metrics["shoulder_width"]},
    )
    calibration_store.setdefault(req.session_id, base)

    angle_diff = metrics["neck_angle"] - base["base_angle"]
    is_slouching = angle_diff > 12.0 or metrics["neck_angle"] > 26.0
    is_too_close = metrics["shoulder_width"] > (base["base_width"] * 1.25)
    is_drowsy = metrics["ear"] < 0.21
    is_yawning = metrics["mar"] > 0.52
    is_distracted = metrics["yaw_ratio"] < 0.45 or metrics["yaw_ratio"] > 2.2

    alerts = []
    if is_slouching:
        alerts.append("slouch")
    if is_too_close:
        alerts.append("proximity")
    if is_drowsy:
        alerts.append("drowsy")
    if is_yawning:
        alerts.append("yawn")
    if is_distracted:
        alerts.append("distracted")

    return {
        "status": "ok",
        "too_dark": False,
        "person_present": True,
        "brightness": round(brightness, 1),
        "metrics": metrics,
        "alerts": alerts,
    }
