import base64
import os
import subprocess
import threading
import time
import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="AI Ergonomic Posture & Voice Study Coach")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5)

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

state = {
    "baseline_angle": 12.0,
    "baseline_neck_len": 110.0,
    "baseline_sh_width": 180.0,
    "calibrated": False,
    "last_neck_angle": 12.0,
    "last_neck_len": 110.0,
    "last_sh_width": 180.0,
    "slouch_start": None,
    "slouch_active": False,
    "slouch_timestamps": [],
    "drowsy_start": None,
    "distract_start": None,
    "total_frames": 0,
    "good_frames": 0,
    "total_slouches": 0,
    "total_drowsy": 0,
    "total_distracted": 0,
    "drowsy_active": False,
    "distract_active": False,
    "last_os_popup": 0.0,
}

class FramePayload(BaseModel):
    image: str
    silent_mode: bool = False

def trigger_windows_popup(title: str, message: str):
    """Triggers a native Windows OS notification over all active apps without extra packages."""
    now = time.time()
    if now - state["last_os_popup"] < 5.0:
        return
    state["last_os_popup"] = now

    def _run_ps():
        if os.name != "nt":
            return
        safe_title = title.replace('"', "'")
        safe_msg = message.replace('"', "'")
        ps_script = f"""
        Add-Type -AssemblyName System.Windows.Forms
        $notify = New-Object System.Windows.Forms.NotifyIcon
        $notify.Icon = [System.Drawing.SystemIcons]::Warning
        $notify.BalloonTipIcon = [System.Windows.Forms.ToolTipIcon]::Warning
        $notify.BalloonTipTitle = "{safe_title}"
        $notify.BalloonTipText = "{safe_msg}"
        $notify.Visible = $true
        $notify.ShowBalloonTip(4000)
        Start-Sleep -Seconds 5
        $notify.Dispose()
        """
        subprocess.Popen(
            ["powershell", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    threading.Thread(target=_run_ps, daemon=True).start()

def calculate_ear(landmarks, eye_indices, w, h):
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    return float((v1 + v2) / (2.0 * horiz)) if horiz > 0 else 0.0

def calculate_neck_angle(ear_pt, shoulder_pt):
    dx = ear_pt[0] - shoulder_pt[0]
    dy = shoulder_pt[1] - ear_pt[1]
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))

def check_head_distraction(landmarks):
    nose_x = landmarks[1].x
    left_x = landmarks[234].x
    right_x = landmarks[454].x
    face_width = abs(right_x - left_x)
    if face_width < 0.01:
        return False
    nose_ratio = (nose_x - left_x) / face_width
    return nose_ratio < 0.28 or nose_ratio > 0.72

@app.get("/")
def health_check():
    return {"status": "AI Posture & Voice Coach Backend Running"}

@app.get("/dashboard")
def serve_dashboard():
    frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html"))
    return FileResponse(frontend_path)

@app.post("/calibrate")
def calibrate_posture():
    state["baseline_angle"] = state["last_neck_angle"]
    state["baseline_neck_len"] = max(state["last_neck_len"], 40.0)
    state["baseline_sh_width"] = max(state["last_sh_width"], 60.0)
    state["calibrated"] = True
    return {"calibrated": True, "baseline_angle": round(state["baseline_angle"], 1)}

@app.post("/reset")
def reset_session():
    state["total_frames"] = 0
    state["good_frames"] = 0
    state["total_slouches"] = 0
    state["total_drowsy"] = 0
    state["total_distracted"] = 0
    state["slouch_timestamps"] = []
    state["slouch_start"] = None
    state["drowsy_start"] = None
    state["distract_start"] = None
    state["slouch_active"] = False
    state["drowsy_active"] = False
    state["distract_active"] = False
    return {"reset": True}

@app.post("/analyze")
def analyze_frame(payload: FramePayload):
    encoded_data = payload.image.split(",")[1] if "," in payload.image else payload.image
    img_bytes = base64.b64decode(encoded_data)
    frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "Invalid frame"}

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pose_res = pose.process(rgb)
    face_res = face_mesh.process(rgb)

    status = "GOOD POSTURE & FOCUSED"
    alert_type = "none"
    voice_msg = ""
    popup_msg = ""
    neck_angle = 0.0
    avg_ear = 0.0
    is_good = True
    keypoints = {}
    now = time.time()

    state["slouch_timestamps"] = [t for t in state["slouch_timestamps"] if now - t <= 60.0]

    # 1. Posture, Bending & Proximity Check
    if pose_res.pose_landmarks:
        lm = pose_res.pose_landmarks.landmark
        l_ear = (int(lm[mp_pose.PoseLandmark.LEFT_EAR].x * w), int(lm[mp_pose.PoseLandmark.LEFT_EAR].y * h))
        r_ear = (int(lm[mp_pose.PoseLandmark.RIGHT_EAR].x * w), int(lm[mp_pose.PoseLandmark.RIGHT_EAR].y * h))
        l_sh = (int(lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w), int(lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h))
        r_sh = (int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w), int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h))

        mid_ear = [(l_ear[0] + r_ear[0]) // 2, (l_ear[1] + r_ear[1]) // 2]
        mid_sh = [(l_sh[0] + r_sh[0]) // 2, (l_sh[1] + r_sh[1]) // 2]
        keypoints = {"l_sh": list(l_sh), "r_sh": list(r_sh), "mid_sh": mid_sh, "mid_ear": mid_ear}

        neck_angle = calculate_neck_angle(mid_ear, mid_sh)
        neck_len = abs(mid_sh[1] - mid_ear[1])
        sh_width = abs(l_sh[0] - r_sh[0])
        sh_tilt = abs(l_sh[1] - r_sh[1])

        state["last_neck_angle"] = neck_angle
        state["last_neck_len"] = neck_len
        state["last_sh_width"] = sh_width

        is_bending = (
            abs(neck_angle - state["baseline_angle"]) > 10.0
            or (state["calibrated"] and neck_len < state["baseline_neck_len"] * 0.82)
            or sh_tilt > 28
        )
        too_close = state["calibrated"] and (sh_width > state["baseline_sh_width"] * 1.25)

        if is_bending:
            if state["slouch_start"] is None:
                state["slouch_start"] = now
            elif now - state["slouch_start"] > 1.0:
                if not state["slouch_active"]:
                    state["slouch_active"] = True
                    state["total_slouches"] += 1
                    state["slouch_timestamps"].append(now)

                bends_in_1min = len(state["slouch_timestamps"])
                if bends_in_1min >= 2:
                    status = f"WARNING: BENT {bends_in_1min}x IN 1 MIN! SIT STRAIGHT!"
                    voice_msg = "Warning! You bent your posture twice in one minute. Please sit straight."
                    popup_msg = f"Apka posture kharab hai! Aap 1 minute mein {bends_in_1min} baar bend ho chuki hain."
                else:
                    status = "ALERT: BENDING / SLOUCHING DETECTED!"
                    voice_msg = "Please straighten your back."
                    popup_msg = "Apka posture kharab hai! Please sit straight."
                alert_type = "slouch"
                is_good = False
        else:
            state["slouch_start"] = None
            state["slouch_active"] = False

        if too_close and alert_type == "none":
            status = "ALERT: TOO CLOSE TO SCREEN!"
            alert_type = "proximity"
            voice_msg = "You are too close to the screen. Please move back."
            popup_msg = "Screen ke bohat qareeb hain! Thora peeche ho kar baithein."
            is_good = False

    # 2. Drowsiness & Distraction Check
    if face_res.multi_face_landmarks:
        flm = face_res.multi_face_landmarks[0].landmark
        avg_ear = (calculate_ear(flm, LEFT_EYE, w, h) + calculate_ear(flm, RIGHT_EYE, w, h)) / 2.0

        if avg_ear < 0.21:
            if state["drowsy_start"] is None:
                state["drowsy_start"] = now
            elif now - state["drowsy_start"] > 1.5:
                if not state["drowsy_active"]:
                    state["drowsy_active"] = True
                    state["total_drowsy"] += 1
                status = "ALERT: DROWSINESS DETECTED!"
                alert_type = "drowsy"
                voice_msg = "Drowsiness detected. Please wake up or take a short break."
                popup_msg = "Drowsiness Alert! Neend aa rahi hai, thora break lein."
                is_good = False
        else:
            state["drowsy_start"] = None
            state["drowsy_active"] = False

        if check_head_distraction(flm):
            if state["distract_start"] is None:
                state["distract_start"] = now
            elif now - state["distract_start"] > 2.5:
                if not state["distract_active"]:
                    state["distract_active"] = True
                    state["total_distracted"] += 1
                if alert_type == "none":
                    status = "ALERT: DISTRACTED (LOOKING AWAY)!"
                    alert_type = "distracted"
                    voice_msg = "Stay focused on your screen."
                    popup_msg = "Distraction Alert! Screen par focus rakhein."
                is_good = False
        else:
            state["distract_start"] = None
            state["distract_active"] = False

    if alert_type != "none" and payload.silent_mode:
        trigger_windows_popup("AI Posture & Focus Alert", popup_msg)

    if pose_res.pose_landmarks or face_res.multi_face_landmarks:
        state["total_frames"] += 1
        if is_good:
            state["good_frames"] += 1
    else:
        status = "USER AWAY — SESSION PAUSED"

    focus_score = int((state["good_frames"] / state["total_frames"]) * 100) if state["total_frames"] > 0 else 100

    return {
        "status": status,
        "alert_type": alert_type,
        "voice_msg": voice_msg,
        "popup_msg": popup_msg,
        "neck_angle": round(neck_angle, 1),
        "baseline_angle": round(state["baseline_angle"], 1),
        "ear": round(avg_ear, 2),
        "focus_score": focus_score,
        "bends_1min": len(state["slouch_timestamps"]),
        "total_slouches": state["total_slouches"],
        "total_drowsy": state["total_drowsy"],
        "total_distracted": state["total_distracted"],
        "keypoints": keypoints,
    }
