# main.py
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2
import final3

# ----- ENV KEYS -----
GROQ_KEY = os.getenv("GROQ_API_KEY")

# ----- APP INIT -----
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"msg": "Backend Running OK"}


# ---------------------------------------------------------
# 📌 ANALYZE IMAGE — SKIN TONE + FACE SHAPE
# ---------------------------------------------------------
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    content = await file.read()

    np_img = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    net = cv2.dnn.readNetFromCaffe(
        "deploy.prototxt",
        "res10_300x300_ssd_iter_140000.caffemodel"
    )

    (h, w) = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)),
                                 1.0, (300, 300), (104, 177, 123))
    net.setInput(blob)
    detections = net.forward()

    last_tone = None
    ratio = 1
    found = False

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < 0.5:
            continue

        found = True
        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * [w, h, w, h]).astype(int)

        face_w = x2 - x1
        face_h = y2 - y1
        ratio = face_w / max(1, face_h)

        cheek = img[
            y1 + int(face_h * 0.55): y1 + int(face_h * 0.70),
            x1 + int(face_w * 0.25): x1 + int(face_w * 0.75)
        ]

        if cheek.size > 0:
            ycb = cv2.cvtColor(cheek, cv2.COLOR_BGR2YCrCb)
            Cr = np.mean(ycb[:, :, 1])
            Cb = np.mean(ycb[:, :, 2])

            score = (Cr - Cb) / (Cr + Cb + 1e-6)

            if score < 0.05:
                last_tone = "cool"
            elif score < 0.18:
                last_tone = "neutral"
            else:
                last_tone = "warm"

    if not found:
        raise HTTPException(status_code=400, detail="Face not found")

    # face-shape
    if ratio < 0.75:
        shape = "long"
    elif ratio < 0.9:
        shape = "oval"
    elif ratio < 1.05:
        shape = "round"
    elif ratio < 1.20:
        shape = "square"
    else:
        shape = "heart"

    return {"complexion": last_tone, "face_shape": shape}


# ---------------------------------------------------------
# 📌 WEATHER
# ---------------------------------------------------------
class WeatherReq(BaseModel):
    city: str


@app.post("/weather")
def get_weather(req: WeatherReq):
    result = final3.get_weather(req.city)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


# ---------------------------------------------------------
# 📌 GENERATE OUTFIT — TEXT (weather-aware)
# ---------------------------------------------------------
class OutfitReq(BaseModel):
    complexion: str
    face_shape: str
    style: str
    occasion: str
    city: str = ""


@app.post("/generate-outfit")
def generate_outfit(req: OutfitReq):

    weather_info = None
    if req.city:
        weather_info = final3.get_weather(req.city)
        if "error" in weather_info:
            weather_info = None

    if weather_info:
        outfit_text = final3.weather_aware_fashion_agent(
            complexion=req.complexion,
            style=req.style,
            occasion=req.occasion,
            weather_info=weather_info,
        )
        hair_text = final3.weather_hairstyle_agent(
            complexion=req.complexion,
            face_shape=req.face_shape,
            weather_info=weather_info,
        )
    else:
        outfit_text = final3.fashion_agent(
            complexion=req.complexion,
            style=req.style,
            occasion=req.occasion,
        )
        hair_text = final3.hairstyle_agent(
            complexion=req.complexion,
            face_shape=req.face_shape,
        )

    return {
        "combined_text": outfit_text + "\n\n" + hair_text,
        "weather": weather_info,
    }


@app.get("/generated_outfit.png")
def serve_img():
    raise HTTPException(410, "Image generation removed — use weather feature instead")


# ---------------------------------------------------------
# 📌 AMAZON REAL CLOTHES
# ---------------------------------------------------------
class RealReq(BaseModel):
    styling_text: str


@app.post("/get-real-clothes")
def get_clothes(req: RealReq):
    dresses, heels = final3.get_real_clothes_and_heels(req.styling_text)
    return {"dresses": dresses, "heels": heels}


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", reload=True, port=8000)
