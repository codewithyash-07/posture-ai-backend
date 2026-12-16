import base64
import os
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pydantic import BaseModel

app = FastAPI(title="PostureAI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Download official MediaPipe Task models on first startup
POSE_MODEL_PATH = "pose_landmarker_lite.task"
FACE_MODEL_PATH = "face_landmarker.task"

if not os.path.exists(POSE_MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        POSE_MODEL_PATH,
    )

if not os.path.exists(FACE_MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        FACE_MODEL_PATH,
    )

pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
)
face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
)

pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)
face_landmarker = vision.FaceLandmarker.create_from_options(face_options)

# State & Calibration
state = {
    "base_angle": 12.0,
    "base_vert": 120.0,
    "base_width": 160.0,
    "calibrated": False,
    "slouch_times": deque(),
    "yawn_times": deque(),
    "total_slouches": 0,
    "total_drowsy": 0,
    "total_yawns": 0,
    "total_distracted": 0,
    "in_slouch": False,
    "in_yawn": False,
    "drowsy_frames": 0,
    "focus_score": 100.0,
}


class FrameRequest(BaseModel):
    image: str
    silent_mode: bool = False
    lang: str = "en"


def dist(p1, p2):
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def compute_ear(landmarks, indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    v1 = dist(pts[1], pts[5])
    v2 = dist(pts[2], pts[4])
    horiz = dist(pts[0], pts[3])
    return (v1 + v2) / (2.0 * horiz + 1e-6)


def compute_mar(landmarks, w, h):
    top = (landmarks[13].x * w, landmarks[13].y * h)
    bottom = (landmarks[14].x * w, landmarks[14].y * h)
    left = (landmarks[78].x * w, landmarks[78].y * h)
    right = (landmarks[308].x * w, landmarks[308].y * h)
    return dist(top, bottom) / (dist(left, right) + 1e-6)


@app.get("/")
def health():
    return {"status": "PostureAI Backend Running with MediaPipe Tasks Engine"}


@app.post("/calibrate")
def calibrate():
    state["calibrated"] = False
    return {"status": "recalibrating"}


@app.post("/reset")
def reset():
    state["slouch_times"].clear()
    state["yawn_times"].clear()
    state["total_slouches"] = 0
    state["total_drowsy"] = 0
    state["total_yawns"] = 0
    state["total_distracted"] = 0
    state["drowsy_frames"] = 0
    state["focus_score"] = 100.0
    return {"status": "reset_done"}


@app.post("/analyze")
def analyze_frame(req: FrameRequest):
    now = time.time()
    try:
        header, encoded = req.image.split(",", 1) if "," in req.image else ("", req.image)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return {"status": "INVALID FRAME", "alert_type": "none", "focus_score": round(state["focus_score"], 1)}

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose_landmarker.detect(mp_image)
    face_res = face_landmarker.detect(mp_image)

    if not pose_res.pose_landmarks:
        return {
            "status": "NO PERSON DETECTED (TIMER PAUSED)",
            "person_present": False,
            "alert_type": "none",
            "neck_angle": 0.0,
            "ear": 0.0,
            "mar": 0.0,
            "bends_1min": len(state["slouch_times"]),
            "yawns_2min": len(state["yawn_times"]),
            "total_slouches": state["total_slouches"],
            "total_yawns": state["total_yawns"],
            "total_drowsy": state["total_drowsy"],
            "total_distracted": state["total_distracted"],
            "focus_score": round(state["focus_score"], 1),
            "keypoints": {},
        }

    lm = pose_res.pose_landmarks[0]
    l_sh = (lm[11].x * w, lm[11].y * h)
    r_sh = (lm[12].x * w, lm[12].y * h)
    l_ear = (lm[7].x * w, lm[7].y * h)
    r_ear = (lm[8].x * w, lm[8].y * h)

    mid_sh = ((l_sh[0] + r_sh[0]) / 2.0, (l_sh[1] + r_sh[1]) / 2.0)
    mid_ear = ((l_ear[0] + r_ear[0]) / 2.0, (l_ear[1] + r_ear[1]) / 2.0)

    dx = abs(mid_ear[0] - mid_sh[0])
    dy = max(1.0, mid_sh[1] - mid_ear[1])
    neck_angle = float(np.degrees(np.arctan2(dx, dy)))
    vert_dist = float(mid_sh[1] - mid_ear[1])
    sh_width = dist(l_sh, r_sh)

    if not state["calibrated"]:
        state["base_angle"] = neck_angle
        state["base_vert"] = max(40.0, vert_dist)
        state["base_width"] = max(60.0, sh_width)
        state["calibrated"] = True

    while state["slouch_times"] and now - state["slouch_times"][0] > 60:
        state["slouch_times"].popleft()
    while state["yawn_times"] and now - state["yawn_times"][0] > 120:
        state["yawn_times"].popleft()

    ear = 0.30
    mar = 0.0
    distracted = False

    if face_res.face_landmarks:
        flm = face_res.face_landmarks[0]
        left_ear = compute_ear(flm, [33, 160, 158, 133, 153, 144], w, h)
        right_ear = compute_ear(flm, [362, 385, 387, 263, 373, 380], w, h)
        ear = (left_ear + right_ear) / 2.0
        mar = compute_mar(flm, w, h)

        nose = (flm[1].x * w, flm[1].y * h)
        l_cheek = (flm[234].x * w, flm[234].y * h)
        r_cheek = (flm[454].x * w, flm[454].y * h)
        ratio = dist(nose, l_cheek) / (dist(nose, r_cheek) + 1e-6)
        if ratio < 0.42 or ratio > 2.35:
            distracted = True

    is_slouching = (
        (neck_angle - state["base_angle"] > 12.0)
        or (vert_dist < state["base_vert"] * 0.78)
        or (sh_width > state["base_width"] * 1.25)
    )
    is_yawning = mar > 0.52

    if is_slouching and not state["in_slouch"]:
        state["in_slouch"] = True
        state["slouch_times"].append(now)
        state["total_slouches"] += 1
        state["focus_score"] = max(0.0, state["focus_score"] - 2.5)
    elif not is_slouching:
        state["in_slouch"] = False

    if is_yawning and not state["in_yawn"]:
        state["in_yawn"] = True
        state["yawn_times"].append(now)
        state["total_yawns"] += 1
        state["focus_score"] = max(0.0, state["focus_score"] - 1.5)
    elif not is_yawning:
        state["in_yawn"] = False

    if ear < 0.21:
        state["drowsy_frames"] += 1
    else:
        state["drowsy_frames"] = 0

    alert_type = "none"
    status = "GOOD POSTURE & FOCUSED"
    voice_en = ""
    voice_ur = ""

    if state["drowsy_frames"] >= 5:
        alert_type = "drowsy"
        status = "DROWSINESS ALERT! WAKE UP"
        state["total_drowsy"] += 1
        state["focus_score"] = max(0.0, state["focus_score"] - 1.0)
        voice_en = "Wake up! You look sleepy. Drink some water."
        voice_ur = "Neend aa rahi hai! Please aankhein kholein aur thora paani pi lein."
    elif is_yawning:
        alert_type = "yawn"
        status = f"YAWNING DETECTED (MAR: {mar:.2f})"
        if len(state["yawn_times"]) >= 2:
            voice_en = "You are yawning repeatedly. Take a 2-minute stretch break!"
            voice_ur = "Aapko bar bar jamhai aa rahi hai, 2 minute ka stretch break le lein!"
        else:
            voice_en = "Feeling tired? Take a deep breath and sit tall."
            voice_ur = "Thakan mehsoos ho rahi hai? Gehri saans lein aur seedhay baithein."
    elif is_slouching:
        alert_type = "posture"
        if len(state["slouch_times"]) >= 2:
            status = f"WARNING: {len(state['slouch_times'])} BENDS IN 1 MIN!"
            voice_en = "Warning! You bent forward multiple times. Straighten your back."
            voice_ur = "Warning! Aap ek minute mein kai baar jhuk chuke hain, kamar seedhi karein."
        else:
            status = "SLOUCHING / TOO CLOSE DETECTED!"
            voice_en = "Posture alert! Sit straight and keep distance from the screen."
            voice_ur = "Posture alert! Kamar seedhi karein aur screen se fasla rakhein."
    elif distracted:
        alert_type = "distracted"
        status = "DISTRACTED! LOOK AT SCREEN"
        state["total_distracted"] += 1
        state["focus_score"] = max(0.0, state["focus_score"] - 0.5)
        voice_en = "Stay focused! Please look back at your study screen."
        voice_ur = "Focus karein! Screen ki taraf tawajjah dein."

    return {
        "status": status,
        "person_present": True,
        "alert_type": alert_type,
        "voice_msg": voice_ur if req.lang == "ur" else voice_en,
        "popup_msg": voice_ur if req.lang == "ur" else voice_en,
        "neck_angle": round(neck_angle, 1),
        "ear": round(ear, 2),
        "mar": round(mar, 2),
        "bends_1min": len(state["slouch_times"]),
        "yawns_2min": len(state["yawn_times"]),
        "total_slouches": state["total_slouches"],
        "total_yawns": state["total_yawns"],
        "total_drowsy": state["total_drowsy"],
        "total_distracted": state["total_distracted"],
        "focus_score": round(state["focus_score"], 1),
        "keypoints": {
            "l_sh": l_sh,
            "r_sh": r_sh,
            "mid_sh": mid_sh,
            "mid_ear": mid_ear,
        },
    }
