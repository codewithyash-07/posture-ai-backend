import base64
import io
import math
import time
from typing import Dict, Any, List
import cv2
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from gtts import gTTS

app = FastAPI(title="PostureAI Final Engine with Real Urdu TTS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

pose_detector = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.45,
    min_tracking_confidence=0.45,
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.45,
    min_tracking_confidence=0.45,
)

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.45,
    min_tracking_confidence=0.45,
)

SESSIONS: Dict[str, Dict[str, Any]] = {}


class FramePayload(BaseModel):
    image: str
    session_id: str = "default"
    device_type: str = "desktop"


def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "calibrated": False,
            "baseline_angle": 12.0,
            "baseline_ear_shoulder_ratio": 0.42,
            "baseline_shoulder_width": None,
            "baseline_face_width": None,
            "slouch_start": None,
            "drowsy_start": None,
            "yawn_start": None,
            "covered_yawn_start": None,
            "distracted_start": None,
            "prox_start": None,
            "smooth_angle": None,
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
    return dist_2d(top, bottom) / (dist_2d(left, right) + 1e-6)


def extract_metrics(frame_bgr: np.ndarray) -> Dict[str, Any]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pose_res = pose_detector.process(rgb)
    face_res = face_mesh.process(rgb)
    hands_res = hands_detector.process(rgb)

    has_pose = pose_res.pose_landmarks is not None
    has_face = bool(face_res.multi_face_landmarks)

    if not has_pose and not has_face:
        return {"person_present": False}

    neck_angle = 10.0
    shoulder_tilt = 0.0
    ear_shoulder_ratio = 0.42
    shoulder_width = 0.45
    distracted = False
    skeleton = {}
    nose_x, nose_y = 0.5, 0.4
    ear_span = 0.16

    if has_pose:
        lm = pose_res.pose_landmarks.landmark
        nose = lm[0]
        l_ear, r_ear = lm[7], lm[8]
        l_sh, r_sh = lm[11], lm[12]

        nose_x, nose_y = nose.x, nose.y
        mid_ear_x = (l_ear.x + r_ear.x) / 2.0
        mid_ear_y = (l_ear.y + r_ear.y) / 2.0
        mid_sh_x = (l_sh.x + r_sh.x) / 2.0
        mid_sh_y = (l_sh.y + r_sh.y) / 2.0

        dx = abs(mid_ear_x - mid_sh_x)
        dy = max(mid_sh_y - mid_ear_y, 0.01)
        neck_angle = math.degrees(math.atan2(dx, dy))

        shoulder_width = max(dist_2d(l_sh, r_sh), 0.01)
        shoulder_tilt = math.degrees(math.atan2(abs(l_sh.y - r_sh.y), abs(l_sh.x - r_sh.x) + 1e-6))
        ear_shoulder_ratio = dy / shoulder_width

        ear_span = max(dist_2d(l_ear, r_ear), 0.01)
        nose_offset = abs(nose.x - mid_ear_x) / ear_span
        distracted = nose_offset > 0.22

        skeleton = {
            "0": {"x": round(nose.x, 3), "y": round(nose.y, 3)},
            "7": {"x": round(l_ear.x, 3), "y": round(l_ear.y, 3)},
            "8": {"x": round(r_ear.x, 3), "y": round(r_ear.y, 3)},
            "11": {"x": round(l_sh.x, 3), "y": round(l_sh.y, 3)},
            "12": {"x": round(r_sh.x, 3), "y": round(r_sh.y, 3)},
        }

    ear_val = 0.30
    mar_val = 0.20
    face_width = ear_span
    mouth_center = None

    if has_face:
        flm = face_res.multi_face_landmarks[0].landmark
        left_ear_ratio = compute_ear(flm, [33, 160, 158, 133, 153, 144])
        right_ear_ratio = compute_ear(flm, [362, 385, 387, 263, 373, 380])
        ear_val = round((left_ear_ratio + right_ear_ratio) / 2.0, 3)
        mar_val = round(compute_mar(flm), 3)
        mouth_center = ((flm[13].x + flm[14].x) / 2.0, (flm[13].y + flm[14].y) / 2.0)
        face_width = max(dist_2d(flm[234], flm[454]), 0.01)
        if not has_pose:
            nose_x, nose_y = flm[1].x, flm[1].y

    hand_over_mouth = False
    target_x = mouth_center[0] if mouth_center else nose_x
    target_y = mouth_center[1] if mouth_center else (nose_y + 0.05)

    if hands_res.multi_hand_landmarks:
        for hlm in hands_res.multi_hand_landmarks:
            for idx in (9, 8, 12, 16):
                pt = hlm.landmark[idx]
                if math.hypot(pt.x - target_x, pt.y - target_y) < max(face_width * 0.55, 0.08):
                    hand_over_mouth = True
                    break
            if hand_over_mouth:
                break

    return {
        "person_present": True,
        "neck_angle": round(neck_angle, 1),
        "shoulder_tilt": round(shoulder_tilt, 1),
        "ear_shoulder_ratio": round(ear_shoulder_ratio, 3),
        "shoulder_width": round(shoulder_width, 3),
        "face_width": round(face_width, 3),
        "ear": ear_val,
        "mar": mar_val,
        "hand_over_mouth": hand_over_mouth,
        "distracted": distracted,
        "skeleton": skeleton,
    }


@app.get("/")
def health_check():
    return {"status": "ok", "engine": "PostureAI Final Engine + gTTS Urdu"}


# Real server-side Urdu/English MP3 Audio endpoint (works on ALL browsers & phones!)
@app.get("/tts")
def text_to_speech(text: str = Query(...), lang: str = Query("ur")):
    try:
        tts_lang = "ur" if lang == "ur" else "en"
        mp3_fp = io.BytesIO()
        gTTS(text=text, lang=tts_lang, slow=False).write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return StreamingResponse(mp3_fp, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/calibrate")
def calibrate(payload: FramePayload):
    try:
        frame = decode_base64_image(payload.image)
        metrics = extract_metrics(frame)
        if not metrics.get("person_present"):
            return {"success": False, "message": "Person not detected clearly"}

        sess = get_session(payload.session_id)
        sess["calibrated"] = True
        sess["baseline_angle"] = metrics["neck_angle"]
        sess["baseline_ear_shoulder_ratio"] = metrics["ear_shoulder_ratio"]
        sess["baseline_shoulder_width"] = metrics["shoulder_width"]
        sess["baseline_face_width"] = metrics["face_width"]
        sess["smooth_angle"] = metrics["neck_angle"]
        return {
            "success": True,
            "baseline": {
                "neck_angle": sess["baseline_angle"],
                "shoulder_width": sess["baseline_shoulder_width"],
                "face_width": sess["baseline_face_width"],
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

        if sess["smooth_angle"] is None:
            sess["smooth_angle"] = metrics["neck_angle"]
        else:
            sess["smooth_angle"] = 0.72 * metrics["neck_angle"] + 0.28 * sess["smooth_angle"]
        smooth_angle = round(sess["smooth_angle"], 1)

        # 1. Posture Check (0.35s)
        angle_slouch = smooth_angle > (sess["baseline_angle"] + 5.5)
        side_tilt = metrics["shoulder_tilt"] > 9.5
        drop_slouch = metrics["ear_shoulder_ratio"] < (sess["baseline_ear_shoulder_ratio"] * 0.80)

        if angle_slouch or side_tilt or drop_slouch:
            if sess["slouch_start"] is None:
                sess["slouch_start"] = now
            elif now - sess["slouch_start"] >= 0.35:
                alerts.append("slouch")
        else:
            sess["slouch_start"] = None

        # 2. Distraction Check (0.35s)
        if metrics["distracted"]:
            if sess["distracted_start"] is None:
                sess["distracted_start"] = now
            elif now - sess["distracted_start"] >= 0.35:
                alerts.append("distracted")
        else:
            sess["distracted_start"] = None

        # 3. SMART YAWN CHECK (Eliminates random hand-on-mouth false alarms!)
        # Case A: Open-mouth yawn sustained for >= 1.2s
        if metrics["mar"] > 0.58:
            if sess["yawn_start"] is None:
                sess["yawn_start"] = now
            elif now - sess["yawn_start"] >= 1.2:
                alerts.append("yawn")
        else:
            sess["yawn_start"] = None

        # Case B: Covered yawn — requires hand over mouth for >= 1.8s AND (eyes squinting OR mouth partially open)
        if metrics["hand_over_mouth"] and (metrics["ear"] < 0.27 or metrics["mar"] > 0.30):
            if sess["covered_yawn_start"] is None:
                sess["covered_yawn_start"] = now
            elif now - sess["covered_yawn_start"] >= 1.8:
                if "yawn" not in alerts:
                    alerts.append("yawn")
        else:
            sess["covered_yawn_start"] = None

        # 4. Drowsiness Check (0.65s)
        if metrics["ear"] < 0.21:
            if sess["drowsy_start"] is None:
                sess["drowsy_start"] = now
            elif now - sess["drowsy_start"] >= 0.65:
                alerts.append("drowsy")
        else:
            sess["drowsy_start"] = None

        # 5. Balanced Proximity Check (laptop + mobile calibrated)
        is_mobile = payload.device_type == "mobile"
        too_close_abs = metrics["face_width"] > (0.46 if is_mobile else 0.36)
        too_close_rel = False
        if sess["calibrated"] and sess["baseline_face_width"]:
            mult = 1.48 if is_mobile else 1.38
            too_close_rel = (
                metrics["face_width"] > (sess["baseline_face_width"] * mult)
                or (sess["baseline_shoulder_width"] and metrics["shoulder_width"] > (sess["baseline_shoulder_width"] * mult))
            )

        if too_close_abs or too_close_rel:
            if sess["prox_start"] is None:
                sess["prox_start"] = now
            elif now - sess["prox_start"] >= 0.55:
                alerts.append("proximity")
        else:
            sess["prox_start"] = None

        return {
            "person_present": True,
            "alerts": alerts,
            "metrics": {
                "neck_angle": smooth_angle,
                "shoulder_tilt": metrics["shoulder_tilt"],
                "baseline_angle": sess["baseline_angle"],
                "ear": metrics["ear"],
                "mar": metrics["mar"],
                "face_width": metrics["face_width"],
                "hand_over_mouth": metrics["hand_over_mouth"],
                "skeleton": metrics["skeleton"],
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
