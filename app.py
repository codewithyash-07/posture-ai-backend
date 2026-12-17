import base64
import math
import time
from typing import Dict, Any, List
import cv2
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="PostureAI Real-Time Ergonomic & Fatigue Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

pose_detector = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# In-memory session store (RAM only — zero video saved)
SESSIONS: Dict[str, Dict[str, Any]] = {}


class FramePayload(BaseModel):
    image: str
    session_id: str = "default"


def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "baseline_angle": 16.0,
            "baseline_shoulder_width": 0.34,
            "slouch_start": None,
            "drowsy_start": None,
            "yawn_start": None,
            "distracted_start": None,
        }
    return SESSIONS[session_id]


def decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image frame")
    return frame


def dist_2d(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def compute_ear(landmarks, indices: List[int]) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    v1 = dist_2d(p2, p6)
    v2 = dist_2d(p3, p5)
    h = dist_2d(p1, p4)
    return (v1 + v2) / (2.0 * h + 1e-6)


def compute_mar(landmarks) -> float:
    top = landmarks[13]
    bottom = landmarks[14]
    left = landmarks[78]
    right = landmarks[308]
    v = dist_2d(top, bottom)
    h = dist_2d(left, right)
    return v / (h + 1e-6)


def extract_metrics(frame_bgr: np.ndarray) -> Dict[str, Any]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pose_res = pose_detector.process(rgb)
    face_res = face_mesh.process(rgb)

    if not pose_res.pose_landmarks:
        return {"person_present": False}

    lm = pose_res.pose_landmarks.landmark
    nose = lm[0]
    l_ear, r_ear = lm[7], lm[8]
    l_sh, r_sh = lm[11], lm[12]

    # Check shoulder visibility to confirm user is at desk
    if l_sh.visibility < 0.45 and r_sh.visibility < 0.45:
        return {"person_present": False}

    mid_ear_x = (l_ear.x + r_ear.x) / 2.0
    mid_ear_y = (l_ear.y + r_ear.y) / 2.0
    mid_sh_x = (l_sh.x + r_sh.x) / 2.0
    mid_sh_y = (l_sh.y + r_sh.y) / 2.0

    dx = abs(mid_ear_x - mid_sh_x)
    dy = abs(mid_sh_y - mid_ear_y) + 1e-6
    neck_angle = round(math.degrees(math.atan2(dx, dy)), 1)
    shoulder_width = round(dist_2d(l_sh, r_sh), 3)

    # Head yaw distraction check
    ear_span = dist_2d(l_ear, r_ear) + 1e-6
    nose_offset = abs(nose.x - mid_ear_x) / ear_span
    distracted = nose_offset > 0.36

    ear_val = 0.30
    mar_val = 0.20
    if face_res.multi_face_landmarks:
        flm = face_res.multi_face_landmarks[0].landmark
        left_ear_ratio = compute_ear(flm, [33, 160, 158, 133, 153, 144])
        right_ear_ratio = compute_ear(flm, [362, 385, 387, 263, 373, 380])
        ear_val = round((left_ear_ratio + right_ear_ratio) / 2.0, 3)
        mar_val = round(compute_mar(flm), 3)

    skeleton = {
        "0": {"x": round(nose.x, 3), "y": round(nose.y, 3)},
        "7": {"x": round(l_ear.x, 3), "y": round(l_ear.y, 3)},
        "8": {"x": round(r_ear.x, 3), "y": round(r_ear.y, 3)},
        "11": {"x": round(l_sh.x, 3), "y": round(l_sh.y, 3)},
        "12": {"x": round(r_sh.x, 3), "y": round(r_sh.y, 3)},
    }

    return {
        "person_present": True,
        "neck_angle": neck_angle,
        "shoulder_width": shoulder_width,
        "ear": ear_val,
        "mar": mar_val,
        "distracted": distracted,
        "skeleton": skeleton,
    }


@app.get("/")
def health_check():
    return {"status": "ok", "engine": "PostureAI MediaPipe RAM-Only Engine"}


@app.post("/calibrate")
def calibrate(payload: FramePayload):
    try:
        frame = decode_base64_image(payload.image)
        metrics = extract_metrics(frame)
        if not metrics.get("person_present"):
            return {"success": False, "message": "Person not detected clearly"}

        sess = get_session(payload.session_id)
        sess["baseline_angle"] = metrics["neck_angle"]
        sess["baseline_shoulder_width"] = metrics["shoulder_width"]
        return {
            "success": True,
            "baseline": {
                "neck_angle": sess["baseline_angle"],
                "shoulder_width": sess["baseline_shoulder_width"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/analyze")
def analyze(payload: FramePayload):
    try:
        frame = decode_base64_image(payload.image)
        metrics = extract_metrics(frame)
        if not metrics.get("person_present"):
            return {"person_present": False, "alerts": []}

        sess = get_session(payload.session_id)
        now = time.time()
        alerts: List[str] = []

        # 1. Slouch check (sustained > 2.5s above baseline + 7 deg)
        if metrics["neck_angle"] > (sess["baseline_angle"] + 7.0):
            if sess["slouch_start"] is None:
                sess["slouch_start"] = now
            elif now - sess["slouch_start"] >= 2.5:
                alerts.append("slouch")
        else:
            sess["slouch_start"] = None

        # 2. Drowsiness check (EAR < 0.21 sustained > 2.0s)
        if metrics["ear"] < 0.21:
            if sess["drowsy_start"] is None:
                sess["drowsy_start"] = now
            elif now - sess["drowsy_start"] >= 2.0:
                alerts.append("drowsy")
        else:
            sess["drowsy_start"] = None

        # 3. Yawn check (MAR > 0.58 sustained > 1.2s)
        if metrics["mar"] > 0.58:
            if sess["yawn_start"] is None:
                sess["yawn_start"] = now
            elif now - sess["yawn_start"] >= 1.2:
                alerts.append("yawn")
        else:
            sess["yawn_start"] = None

        # 4. Screen proximity check
        if metrics["shoulder_width"] > (sess["baseline_shoulder_width"] * 1.28):
            alerts.append("proximity")

        # 5. Head-turn distraction check (> 3.0s)
        if metrics["distracted"]:
            if sess["distracted_start"] is None:
                sess["distracted_start"] = now
            elif now - sess["distracted_start"] >= 3.0:
                alerts.append("distracted")
        else:
            sess["distracted_start"] = None

        return {
            "person_present": True,
            "alerts": alerts,
            "metrics": {
                "neck_angle": metrics["neck_angle"],
                "baseline_angle": sess["baseline_angle"],
                "ear": metrics["ear"],
                "mar": metrics["mar"],
                "skeleton": metrics["skeleton"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
