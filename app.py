import os
import math
import base64
import cv2
import httpx
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(title="PostureAI Coco Backend")

# Explicit CORS for Netlify & local frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# ---------- MediaPipe Setup (Low-RAM for Render Free Tier) ----------
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=0,
    min_detection_confidence=0.5,
)
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5,
)

# ---------- Calibration State ----------
state = {
    "baseline_neck": 12.0,
    "baseline_tilt": 0.0,
    "baseline_face_w": 0.24,
    "last_metrics": {
        "neck_angle": 0.0,
        "shoulder_tilt": 0.0,
        "ear": 0.30,
        "mar": 0.15,
        "face_width": 0.24,
    },
}

# ---------- Helper Math Functions ----------
def decode_image(data_url: str):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def calc_ear(landmarks, indices):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in indices]
    v1 = dist(p2, p6)
    v2 = dist(p3, p5)
    h = dist(p1, p4)
    return (v1 + v2) / (2.0 * h) if h > 1e-6 else 0.3


def calc_mar(landmarks):
    top = landmarks[13]
    bottom = landmarks[14]
    left = landmarks[78]
    right = landmarks[308]
    h = dist(left, right)
    return dist(top, bottom) / h if h > 1e-6 else 0.1


# ---------- Endpoints ----------
@app.get("/")
def health_check():
    return {"status": "ok", "service": "PostureAI Coco Backend (Auto-Fallback Ready)"}


@app.post("/analyze")
async def analyze(request: Request):
    body = await request.json()
    image_b64 = body.get("image")
    if not image_b64:
        return {"person_present": False, "metrics": {}, "alerts": []}

    frame = decode_image(image_b64)
    if frame is None:
        return {"person_present": False, "metrics": {}, "alerts": []}

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pose_res = pose.process(rgb)
    face_res = face_mesh.process(rgb)

    if not pose_res.pose_landmarks:
        return {"person_present": False, "metrics": {}, "alerts": []}

    lm = pose_res.pose_landmarks.landmark
    l_sh = lm[11]
    r_sh = lm[12]
    l_ear = lm[7]
    r_ear = lm[8]

    mid_sh_x = (l_sh.x + r_sh.x) / 2.0
    mid_sh_y = (l_sh.y + r_sh.y) / 2.0
    mid_ear_x = (l_ear.x + r_ear.x) / 2.0
    mid_ear_y = (l_ear.y + r_ear.y) / 2.0

    dx = mid_ear_x - mid_sh_x
    dy = mid_sh_y - mid_ear_y
    neck_angle = abs(math.degrees(math.atan2(dx, max(dy, 1e-6))))

    sh_dx = abs(r_sh.x - l_sh.x)
    sh_dy = r_sh.y - l_sh.y
    shoulder_tilt = math.degrees(math.atan2(sh_dy, max(sh_dx, 1e-6)))

    ear_val = 0.30
    mar_val = 0.15
    face_width = state["last_metrics"]["face_width"]

    if face_res.multi_face_landmarks:
        flm = face_res.multi_face_landmarks[0].landmark
        left_eye = calc_ear(flm, [33, 160, 158, 133, 153, 144])
        right_eye = calc_ear(flm, [362, 385, 387, 263, 373, 380])
        ear_val = (left_eye + right_eye) / 2.0
        mar_val = calc_mar(flm)
        face_width = dist(flm[234], flm[454])

    metrics = {
        "neck_angle": round(neck_angle, 1),
        "shoulder_tilt": round(shoulder_tilt, 1),
        "ear": round(ear_val, 3),
        "mar": round(mar_val, 3),
        "face_width": round(face_width, 3),
        "skeleton": {
            "7": {"x": l_ear.x, "y": l_ear.y},
            "8": {"x": r_ear.x, "y": r_ear.y},
            "11": {"x": l_sh.x, "y": l_sh.y},
            "12": {"x": r_sh.x, "y": r_sh.y},
        },
    }
    state["last_metrics"] = metrics

    alerts = []
    if neck_angle > state["baseline_neck"] + 12:
        alerts.append("Straighten your neck")
    if abs(shoulder_tilt - state["baseline_tilt"]) > 8:
        alerts.append("Level your shoulders")
    if face_width > max(0.36, state["baseline_face_w"] + 0.11):
        alerts.append("Too close to screen")
    if ear_val < 0.21:
        alerts.append("Eyes look drowsy — blink or rest")
    if mar_val > 0.62:
        alerts.append("Yawning detected — take a quick breath")

    return {"person_present": True, "metrics": metrics, "alerts": alerts}


@app.post("/calibrate")
def calibrate():
    m = state["last_metrics"]
    state["baseline_neck"] = m.get("neck_angle", 12.0)
    state["baseline_tilt"] = m.get("shoulder_tilt", 0.0)
    state["baseline_face_w"] = m.get("face_width", 0.24)
    return {
        "status": "calibrated",
        "baseline": {
            "neck_angle": state["baseline_neck"],
            "shoulder_tilt": state["baseline_tilt"],
            "face_width": state["baseline_face_w"],
        },
    }


@app.post("/reset")
def reset():
    state["baseline_neck"] = 12.0
    state["baseline_tilt"] = 0.0
    state["baseline_face_w"] = 0.24
    return {"status": "reset"}


@app.options("/coach")
async def coach_options():
    return JSONResponse(
        content={"ok": True},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
        },
    )


@app.post("/coach")
async def ask_coach(request: Request):
    data = await request.json()
    user_message = data.get("message", "")
    stats = data.get("stats", {})
    language = data.get("language", "english")

    lang_rules = {
        "english": "Reply in natural, clear English.",
        "roman_urdu": (
            "Reply in friendly Roman Urdu (Urdu written in English alphabet, "
            "e.g. 'Aap ka focus score acha hai, bas neck seedhi rakhein.')."
        ),
        "urdu": "Reply in clear Urdu script (اردو).",
    }
    lang_instruction = lang_rules.get(language, lang_rules["english"])

    prompt = (
        "You are Coco, a cute, smart, friendly voice assistant for students and developers inside PostureAI. "
        f"{lang_instruction} "
        "You give ergonomic/posture/focus coaching using live stats when relevant, "
        "and answer general study, coding, or tech questions directly. "
        "Keep answers concise (2 to 3 short sentences) because they will be read aloud by voice.\n\n"
        f"Live posture stats (use only if relevant): {stats}\n"
        f"User asks: {user_message}"
    )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return JSONResponse(
            {"reply": "GEMINI_API_KEY is missing on the server. Add it in Render Environment Variables."},
            headers={"Access-Control-Allow-Origin": "*"},
        )

    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    # Try gemini-4-hydrogen first; auto-fallback if 503/high demand/timeout
    models_to_try = ["gemini-4-hydrogen", "gemini-2.5-flash", "gemini-2.0-flash"]
    last_error = "All models failed"

    timeout = httpx.Timeout(20.0, connect=8.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for model_name in models_to_try:
            payload = {
                "model": model_name,
                "input": prompt,
            }
            try:
                res = await client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    body = res.json()
                    reply = body.get("output_text") or (
                        body["outputs"][-1]["text"] if body.get("outputs") else str(body)
                    )
                    return JSONResponse(
                        {"reply": reply},
                        headers={"Access-Control-Allow-Origin": "*"},
                    )
                last_error = f"{model_name} ({res.status_code}): {res.text[:160]}"
            except httpx.TimeoutException:
                last_error = f"{model_name} timed out"
            except Exception as e:
                last_error = f"{model_name} error: {type(e).__name__} - {str(e)}"

    return JSONResponse(
        {"reply": f"Coach busy right now: {last_error}"},
        headers={"Access-Control-Allow-Origin": "*"},
    )
