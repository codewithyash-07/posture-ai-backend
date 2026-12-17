import base64
import math
import os
import subprocess
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="PostureAI Backend")

# CORS configuration (allows requests from Netlify, localhost, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MediaPipe initialization
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# State tracking
state = {
    "calibrated_angle": 12.0,
    "last_angle": 0.0,
    "total_slouches": 0,
    "total_drowsy": 0,
    "total_distracted": 0,
    "bend_timestamps": deque(),
    "is_slouching": False,
    "focus_score": 100,
    "last_notif_time": 0,
}

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


class FrameRequest(BaseModel):
    image: str
    silent_mode: bool = False


def send_windows_notification(title: str, message: str):
    """Send balloon notification only when running on Windows."""
    if os.name != "nt":
        return
    now = time.time()
    if now - state["last_notif_time"] < 6:
        return
    state["last_notif_time"] = now
    ps_script = f"""
    Add-Type -AssemblyName System.Windows.Forms
    $notify = New-Object System.Windows.Forms.NotifyIcon
    $notify.Icon = [System.Drawing.SystemIcons]::Warning
    $notify.BalloonTipIcon = 'Warning'
    $notify.BalloonTipTitle = '{title}'
    $notify.BalloonTipText = '{message}'
    $notify.Visible = $true
    $notify.ShowBalloonTip(4000)
    Start-Sleep -Seconds 4
    $notify.Dispose()
    """
    try:
        subprocess.Popen(["powershell", "-WindowStyle", "Hidden", "-Command", ps_script])
    except Exception:
        pass


def calc_ear(landmarks, indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    v1 = math.dist(pts[1], pts[5])
    v2 = math.dist(pts[2], pts[4])
    horiz = math.dist(pts[0], pts[3])
    return (v1 + v2) / (2.0 * horiz) if horiz > 0 else 0.0


def decode_base64_image(data_url: str):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


@app.get("/")
def root():
    return {"status": "AI Posture & Voice Coach Backend Running"}


@app.post("/calibrate")
def calibrate():
    if state["last_angle"] > 0:
        state["calibrated_angle"] = state["last_angle"]
    return {"status": "calibrated", "baseline_angle": round(state["calibrated_angle"], 1)}


@app.post("/reset")
def reset():
    state["total_slouches"] = 0
    state["total_drowsy"] = 0
    state["total_distracted"] = 0
    state["bend_timestamps"].clear()
    state["is_slouching"] = False
    state["focus_score"] = 100
    return {"status": "reset"}


@app.post("/analyze")
def analyze(req: FrameRequest):
    try:
        frame = decode_base64_image(req.image)
        if frame is None:
            return {
                "status": "INVALID FRAME",
                "alert_type": "none",
                "voice_msg": "",
                "popup_msg": "",
                "neck_angle": 0.0,
                "ear": 0.0,
                "bends_1min": 0,
                "total_slouches": state["total_slouches"],
                "total_drowsy": state["total_drowsy"],
                "total_distracted": state["total_distracted"],
                "focus_score": state["focus_score"],
                "keypoints": {},
            }

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_res = pose.process(rgb)
        face_res = face_mesh.process(rgb)

        now = time.time()
        while state["bend_timestamps"] and now - state["bend_timestamps"][0] > 60:
            state["bend_timestamps"].popleft()

        neck_angle = 0.0
        ear = 0.0
        keypoints = {}
        status = "GOOD POSTURE • STAY FOCUSED"
        alert_type = "none"
        voice_msg = ""
        popup_msg = ""

        # Pose check
        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks.landmark
            l_sh = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h)
            r_sh = (lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w, lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h)
            l_ear = (lm[mp_pose.PoseLandmark.LEFT_EAR].x * w, lm[mp_pose.PoseLandmark.LEFT_EAR].y * h)
            r_ear = (lm[mp_pose.PoseLandmark.RIGHT_EAR].x * w, lm[mp_pose.PoseLandmark.RIGHT_EAR].y * h)

            mid_sh = ((l_sh[0] + r_sh[0]) / 2.0, (l_sh[1] + r_sh[1]) / 2.0)
            mid_ear = ((l_ear[0] + r_ear[0]) / 2.0, (l_ear[1] + r_ear[1]) / 2.0)

            dx = mid_ear[0] - mid_sh[0]
            dy = mid_sh[1] - mid_ear[1]
            neck_angle = abs(math.degrees(math.atan2(dx, max(dy, 1.0))))
            state["last_angle"] = neck_angle

            keypoints = {
                "l_sh": [int(l_sh[0]), int(l_sh[1])],
                "r_sh": [int(r_sh[0]), int(r_sh[1])],
                "mid_sh": [int(mid_sh[0]), int(mid_sh[1])],
                "mid_ear": [int(mid_ear[0]), int(mid_ear[1])],
            }

            if neck_angle > state["calibrated_angle"] + 14.0:
                if not state["is_slouching"]:
                    state["is_slouching"] = True
                    state["total_slouches"] += 1
                    state["bend_timestamps"].append(now)
                    state["focus_score"] = max(0, state["focus_score"] - 3)
                status = "⚠️ POSTURE ALERT: SIT STRAIGHT!"
                alert_type = "posture"
                voice_msg = "Please sit straight and align your back."
                popup_msg = "Apka posture kharab hai! Please sit straight."
                if req.silent_mode:
                    send_windows_notification("PostureAI Alert", popup_msg)
            else:
                state["is_slouching"] = False
        else:
            status = "PAUSED • NO PERSON DETECTED"

        # Eye Aspect Ratio (Drowsiness) check
        if face_res.multi_face_landmarks:
            f_lm = face_res.multi_face_landmarks[0].landmark
            l_ear_val = calc_ear(f_lm, LEFT_EYE, w, h)
            r_ear_val = calc_ear(f_lm, RIGHT_EYE, w, h)
            ear = (l_ear_val + r_ear_val) / 2.0

            if ear < 0.19 and alert_type == "none":
                state["total_drowsy"] += 1
                state["focus_score"] = max(0, state["focus_score"] - 2)
                status = "😴 DROWSINESS ALERT: WAKE UP!"
                alert_type = "drowsy"
                voice_msg = "You look drowsy. Please take a quick stretch."
                popup_msg = "Aap drowsy lag rahe hain! Take a short break."

        return {
            "status": status,
            "alert_type": alert_type,
            "voice_msg": voice_msg,
            "popup_msg": popup_msg,
            "neck_angle": round(neck_angle, 1),
            "ear": round(ear, 2),
            "bends_1min": len(state["bend_timestamps"]),
            "total_slouches": state["total_slouches"],
            "total_drowsy": state["total_drowsy"],
            "total_distracted": state["total_distracted"],
            "focus_score": state["focus_score"],
            "keypoints": keypoints,
        }
    except Exception as e:
        return {
            "status": f"BACKEND ERROR: {str(e)}",
            "alert_type": "none",
            "voice_msg": "",
            "popup_msg": "",
            "neck_angle": 0.0,
            "ear": 0.0,
            "bends_1min": 0,
            "total_slouches": state["total_slouches"],
            "total_drowsy": state["total_drowsy"],
            "total_distracted": state["total_distracted"],
            "focus_score": state["focus_score"],
            "keypoints": {},
        }
